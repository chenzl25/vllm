// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Split media items into chunks that the engine encodes one at a time.
//!
//! This works on finished features, right before they go to the engine, so
//! media processors, prompt expansion and the wire only see whole items.

use std::collections::HashMap;
use std::ops::Range;

use itertools::izip;
use vllm_engine_core_client::protocol::dtype::TensorDtype;
use vllm_engine_core_client::protocol::multimodal::{
    MmFeatureSpec, MmFeatures, MmField, MmFieldElem, MmKwargValue, MmKwargsItem, MmModality,
    MmSlice, PlaceholderRange, SliceSpec,
};
use vllm_engine_core_client::protocol::tensor::WireTensor;

use super::MmCachePins;
use crate::error::{Result, bail_invalid_preprocessed_multimodal, invalid_preprocessed_multimodal};

/// Splits a model's media items under `--mm-encoder-max-input-size`.
#[derive(Debug)]
pub(crate) struct ItemChunker {
    /// See [`super::MultimodalOverrides::chunk_grid_keys`].
    pub grid_keys: HashMap<MmModality, &'static str>,
    /// Most encoder input in a chunk, unless a single unit is over it.
    pub max_input_size: usize,
}

/// A run of an item's units, and the kwargs that encode it.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Chunk {
    pub units: Range<usize>,
    pub data: MmKwargsItem,
    /// The key `data` is cached by, if it is an SHM address.
    pub cache_key: Option<String>,
}

impl ItemChunker {
    /// Replace every item over the size limit by its chunks. Items without an
    /// encoder input stay whole, since their producer has chosen their keys.
    ///
    /// `mm_cache` holds the items that were prepared with it.
    pub fn chunk_features(
        &self,
        items: MmFeatures,
        mm_cache: Option<&MmCachePins>,
    ) -> Result<MmFeatures> {
        let mut features = Vec::with_capacity(items.len());
        for item in items {
            let chunks = match &item.data {
                Some(data) if !item.is_metadata_only => mm_cache
                    .zip(item.mm_hash.as_deref())
                    .and_then(|(cache, hash)| cache.cached_chunks(hash, data))
                    .or_else(|| self.chunk(item.modality, data)),
                _ => None,
            };
            match chunks {
                Some(chunks) => features.extend(chunk_feature(&item, chunks)?),
                None => features.push(item),
            }
        }
        Ok(features)
    }

    /// The chunks of an item's kwargs, or `None` if it stays whole.
    pub(super) fn chunk(&self, modality: MmModality, data: &MmKwargsItem) -> Option<Vec<Chunk>> {
        let grid_key = *self.grid_keys.get(&modality)?;
        let [units, height, width] = read_grid(data.get(grid_key)?)?;
        let units_per_chunk = self.max_input_size.checked_div(height.checked_mul(width)?)?.max(1);
        let mut rows = data.values().filter_map(flat_rows).peekable();
        if units <= units_per_chunk
            || rows.peek().is_none()
            || !rows.all(|rows| rows > 0 && rows.is_multiple_of(units))
        {
            return None;
        }
        let chunks = (0..units).step_by(units_per_chunk).map(|start| {
            let chunk = start..units.min(start + units_per_chunk);
            let mut data = data.clone();
            for (key, elem) in &mut data {
                if key == grid_key {
                    let grid = [chunk.len(), height, width].map(|size| size as i64);
                    let grid = WireTensor::from_i64(vec![3], grid.to_vec()).unwrap();
                    elem.data = Some(MmKwargValue::Tensor(grid));
                } else {
                    slice_rows(elem, units, &chunk);
                }
            }
            Chunk {
                units: chunk,
                data,
                cache_key: None,
            }
        });
        Some(chunks.collect())
    }
}

fn read_grid(elem: &MmFieldElem) -> Option<[usize; 3]> {
    let Some(MmKwargValue::Tensor(grid)) = &elem.data else {
        return None;
    };
    if grid.dtype != TensorDtype::I64 {
        return None;
    }
    let (sizes, _) = grid.data.as_raw_view()?.as_chunks();
    let sizes = sizes.iter().map(|&size| usize::try_from(i64::from_ne_bytes(size)).ok());
    sizes.collect::<Option<Vec<_>>>()?.try_into().ok()
}

/// The rows of a flat field, or 0 if they cannot be sliced.
fn flat_rows(elem: &MmFieldElem) -> Option<usize> {
    let MmField::Flat(field) = &elem.field else {
        return None;
    };
    match &elem.data {
        Some(MmKwargValue::Tensor(tensor))
            if field.dim == 0 && tensor.data.as_raw_view().is_some() =>
        {
            tensor.shape.first().copied()
        }
        _ => Some(0),
    }
}

/// Keep the rows of `chunk` in a flat field that has rows for `units` units,
/// without copying them.
fn slice_rows(elem: &mut MmFieldElem, units: usize, chunk: &Range<usize>) {
    let (Some(MmKwargValue::Tensor(tensor)), MmField::Flat(field)) =
        (&mut elem.data, &mut elem.field)
    else {
        return;
    };
    let bytes = tensor.data.as_raw_view().expect("flat rows are stored inline");
    let unit_bytes = bytes.len() / units;
    let bytes = bytes.slice(chunk.start * unit_bytes..chunk.end * unit_bytes);
    let mut shape = tensor.shape.clone();
    shape[0] = shape[0] / units * chunk.len();
    field.slices = vec![MmSlice::Slice(SliceSpec {
        start: Some(0),
        stop: Some(shape[0] as isize),
        step: None,
    })];
    *tensor = WireTensor::from_raw_bytes(tensor.dtype, shape, bytes);
}

/// One feature per chunk of `item`. Its identifier names the units it covers,
/// so servers with different size limits can share encoder outputs.
fn chunk_feature(item: &MmFeatureSpec, chunks: Vec<Chunk>) -> Result<Vec<MmFeatureSpec>> {
    let ranges = chunk_range(&item.mm_position, &chunks)?;
    let features = izip!(chunks, ranges).map(|(chunk, mm_position)| MmFeatureSpec {
        data: Some(chunk.data),
        modality: item.modality,
        identifier: format!(
            "{}@{}:{}",
            item.identifier, chunk.units.start, chunk.units.end
        ),
        mm_position,
        mm_hash: chunk.cache_key,
        is_metadata_only: false,
    });
    Ok(features.collect())
}

/// Split a placeholder range whose units take the same number of embeddings
/// each. A chunk ends with its last embedding, and the last one with the range.
fn chunk_range(range: &PlaceholderRange, chunks: &[Chunk]) -> Result<Vec<PlaceholderRange>> {
    let mask = match &range.is_embed {
        Some(mask) => (mask.data.as_raw_view())
            .ok_or_else(|| invalid_preprocessed_multimodal!("is_embed must be inline"))?
            .clone(),
        None => vec![1; range.length].into(),
    };
    let embeds: Vec<usize> = (0..mask.len()).filter(|&index| mask[index] != 0).collect();
    let units = chunks.last().map_or(0, |chunk| chunk.units.end);
    if embeds.is_empty() || !embeds.len().is_multiple_of(units) {
        bail_invalid_preprocessed_multimodal!(
            "{} placeholder embeddings do not divide into the {units} units of the item",
            embeds.len()
        );
    }
    let embeds_per_unit = embeds.len() / units;
    let mut start = 0;
    let ranges = chunks.iter().map(|chunk| {
        let end = if chunk.units.end == units {
            range.length
        } else {
            embeds[chunk.units.end * embeds_per_unit - 1] + 1
        };
        let mask = mask.slice(start..end);
        let chunk = PlaceholderRange {
            offset: range.offset + start,
            length: mask.len(),
            is_embed: Some(WireTensor::from_raw_bytes(
                TensorDtype::Bool,
                vec![mask.len()],
                mask,
            )),
        };
        start = end;
        chunk
    });
    Ok(ranges.collect())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use expect_test::expect;
    use llm_multimodal::{Modality, PromptReplacement};
    use vllm_engine_core_client::protocol::multimodal::{MmBatchedField, MmFlatField};
    use vllm_engine_core_client::protocol::tensor::WireArrayData;
    use vllm_mm_cache::{MmCacheConfig, MmHandouts as _};

    use super::super::cache::test_shm_cache;
    use super::super::tests::{glm53_flash_info, glm53_flash_video_config};
    use super::super::{MmCacheItem, MmProcessorCache};
    use super::*;

    fn chunker(max_input_size: usize) -> Arc<ItemChunker> {
        let info = glm53_flash_info(glm53_flash_video_config());
        Arc::new(info.item_chunker(max_input_size.try_into().unwrap()))
    }

    fn pins(cache: &Arc<MmProcessorCache>, chunker: &Arc<ItemChunker>) -> MmCachePins {
        MmCachePins::from(cache.pins()).with_chunker(Some(Arc::clone(chunker)))
    }

    /// `units` units of four patches, where each patch repeats its index.
    fn video_data(units: usize, patch_len: usize) -> MmKwargsItem {
        let grid = WireTensor::from_i64(vec![3], vec![units as i64, 2, 2]).unwrap();
        let pixels = (0..4 * units).flat_map(|patch| vec![patch as u8; patch_len]);
        MmKwargsItem::from([
            (
                "pixel_values_videos".to_owned(),
                MmFieldElem {
                    data: Some(MmKwargValue::Tensor(WireTensor::from_raw_bytes(
                        TensorDtype::U8,
                        vec![4 * units, patch_len],
                        pixels.collect::<Vec<_>>().into(),
                    ))),
                    field: MmField::Flat(MmFlatField {
                        slices: Vec::new(),
                        dim: 0,
                        keep_on_cpu: false,
                    }),
                },
            ),
            (
                "video_grid_thw".to_owned(),
                MmFieldElem {
                    data: Some(MmKwargValue::Tensor(grid)),
                    field: MmField::Batched(MmBatchedField { keep_on_cpu: true }),
                },
            ),
        ])
    }

    /// The video at offset 10, where each unit is a text token, an embedding
    /// and an end token.
    fn video(data: MmKwargsItem) -> MmFeatureSpec {
        MmFeatureSpec {
            data: Some(data),
            modality: MmModality::Video,
            identifier: "uuid:a".to_owned(),
            mm_position: PlaceholderRange {
                offset: 10,
                length: 15,
                is_embed: Some(WireTensor::from_raw_bytes(
                    TensorDtype::Bool,
                    vec![15],
                    [0, 1, 0].repeat(5).into(),
                )),
            },
            mm_hash: Some("uuid:a".to_owned()),
            is_metadata_only: false,
        }
    }

    fn describe(features: &[MmFeatureSpec]) -> String {
        let bytes = |tensor: &WireTensor| match &tensor.data {
            WireArrayData::RawView(bytes) => bytes.to_vec(),
            WireArrayData::AuxIndex(_) => panic!("tensor should be inline"),
        };
        let lines = features.iter().map(|feature| {
            let PlaceholderRange {
                offset,
                length,
                is_embed,
            } = &feature.mm_position;
            let data = feature.data.as_ref().unwrap();
            let pixels = data.get("pixel_values_videos").map_or("shm".to_owned(), |elem| {
                let Some(MmKwargValue::Tensor(pixels)) = &elem.data else {
                    panic!("pixels should be a tensor");
                };
                format!("{:?}{:?}", pixels.shape, bytes(pixels))
            });
            let [units, _, _] = read_grid(&data["video_grid_thw"]).unwrap();
            let mask = is_embed.as_ref().map(bytes).unwrap();
            format!(
                "{} {offset}+{length} {mask:?} units={units} {pixels}\n",
                feature.identifier
            )
        });
        lines.collect()
    }

    /// Put a video as preparing it on a cache miss does.
    fn put(pins: &MmCachePins, hash: &str, data: MmKwargsItem) -> MmKwargsItem {
        let replacement = PromptReplacement::sequence(Modality::Video, "<|video|>", vec![1]);
        pins.put_or_inline(hash, MmCacheItem::new(data, Arc::new(replacement))).data
    }

    #[test]
    fn items_over_the_limit_become_one_feature_per_chunk() {
        let whole = video(video_data(5, 1));
        let features = chunker(8).chunk_features(vec![whole.clone()], None).unwrap();
        expect![[r#"
            uuid:a@0:2 10+5 [0, 1, 0, 0, 1] units=2 [8, 1][0, 1, 2, 3, 4, 5, 6, 7]
            uuid:a@2:4 15+6 [0, 0, 1, 0, 0, 1] units=2 [8, 1][8, 9, 10, 11, 12, 13, 14, 15]
            uuid:a@4:5 21+4 [0, 0, 1, 0] units=1 [4, 1][16, 17, 18, 19]
        "#]]
        .assert_eq(&describe(&features));

        // One unit is the smallest chunk, and an item within the limit stays
        // as it is.
        let features = chunker(1).chunk_features(vec![whole.clone()], None).unwrap();
        assert_eq!(features.len(), 5);
        let features = chunker(20).chunk_features(vec![whole.clone()], None).unwrap();
        assert_eq!(features, [whole]);
    }

    /// A consumer that takes the embeddings of a remote encoder looks them up by
    /// the producer's key.
    #[test]
    fn items_without_an_encoder_input_keep_their_key() {
        let metadata = video(video_data(5, 1)).cpu_subset();
        let features = chunker(8).chunk_features(vec![metadata.clone()], None).unwrap();
        assert_eq!(features, [metadata]);
    }

    #[test]
    fn a_placeholder_that_does_not_fit_the_grid_is_an_invalid_request() {
        let mut item = video(video_data(5, 1));
        item.mm_position.is_embed = None;
        item.mm_position.length = 14;
        let error = chunker(8).chunk_features(vec![item], None).unwrap_err();
        expect!["invalid inline multimodal features: 14 placeholder embeddings do not divide into the 5 units of the item"].assert_eq(&error.to_string());
    }

    #[test]
    fn cached_items_are_sent_as_the_addresses_of_their_chunks() {
        let (cache, chunker) = (test_shm_cache(), chunker(8));
        let inline = chunker.chunk_features(vec![video(video_data(5, 1))], None).unwrap();

        let cold = pins(&cache, &chunker);
        let sent = put(&cold, "uuid:a", video_data(5, 1));
        let features = chunker.chunk_features(vec![video(sent)], Some(&cold)).unwrap();
        expect![[r#"
            uuid:a@0:2 10+5 [0, 1, 0, 0, 1] units=2 shm
            uuid:a@2:4 15+6 [0, 0, 1, 0, 0, 1] units=2 shm
            uuid:a@4:5 21+4 [0, 0, 1, 0] units=1 shm
        "#]]
        .assert_eq(&describe(&features));
        assert_eq!(cache.cached_len(), 3);
        for (feature, inline) in features.iter().zip(&inline) {
            assert_eq!(feature.identifier, inline.identifier);
            assert_eq!(feature.mm_position, inline.mm_position);
        }
        cache.hand_out(&features).unwrap();

        let warm = pins(&cache, &chunker);
        let hit = warm.get_cached("uuid:a").unwrap().data;
        assert_eq!(
            chunker.chunk_features(vec![video(hit)], Some(&warm)).unwrap(),
            features
        );
    }

    /// Eviction can remove the first chunk of an item and leave the others,
    /// which must not get in the way of the item, nor pass for another video
    /// under the same UUID.
    #[test]
    fn chunks_left_by_eviction_are_not_reused() {
        let chunker = chunker(8);
        let cache = MmProcessorCache::create(MmCacheConfig {
            shm_name: MmCacheConfig::unique_shm_name(),
            data_buffer_size: 64_000,
            max_object_size: 24_000,
        });
        let cache = Arc::new(cache.unwrap());
        cache.set_n_readers(1);
        // Fill the cache with five items of 8 kB, then one of 8 + 8 + 4 kB.
        for index in 0..5 {
            put(
                &pins(&cache, &chunker),
                &index.to_string(),
                video_data(2, 1000),
            );
        }
        put(&pins(&cache, &chunker), "uuid:a", video_data(5, 1000));
        assert_eq!(cache.cached_len(), 8);
        // Making room for one more evicts 48 kB.
        put(&pins(&cache, &chunker), "last", video_data(2, 1000));
        assert!(!cache.is_cached("uuid:a"));
        assert_eq!(cache.cached_len(), 3);

        let again = pins(&cache, &chunker);
        let sent = put(&again, "uuid:a", video_data(5, 1000));
        assert_eq!(cache.cached_len(), 6);
        let features = chunker.chunk_features(vec![video(sent)], Some(&again)).unwrap();
        cache.hand_out(&features).unwrap();
        let ids =
            features.iter().map(|feature| {
                match feature.data.as_ref().unwrap()["monotonic_id"].data {
                    Some(MmKwargValue::Int(id)) => id,
                    _ => panic!("chunks should be in shm"),
                }
            });
        assert_eq!(ids.collect::<Vec<_>>(), [9, 10, 11]);
    }
}
