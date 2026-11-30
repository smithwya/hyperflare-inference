/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Token bytes before UTF-8 replacement and stream-boundary whitespace cleanup.

use crate::Result;
use tokenizers::{Decoder, Tokenizer, decoders::DecoderWrapper};

pub(super) struct VocabularyBytes {
    data: Vec<u8>,
    offsets: Vec<u32>,
    special: Vec<u64>,
    pure_byte_level: bool,
}

impl VocabularyBytes {
    pub fn is_pure_byte_level(tokenizer: &Tokenizer) -> bool {
        match tokenizer.get_decoder() {
            Some(DecoderWrapper::ByteLevel(_)) => true,
            Some(DecoderWrapper::Sequence(sequence)) => {
                let decoders = sequence.get_decoders();
                decoders.len() == 1 && matches!(decoders[0], DecoderWrapper::ByteLevel(_))
            }
            _ => false,
        }
    }

    pub fn new(tokenizer: &Tokenizer) -> Result<Self> {
        let mut mapping = std::collections::HashMap::new();
        let mut extension = u32::from(u8::MAX) + 1;
        for byte in 0..=u32::from(u8::MAX) {
            // GPT-2 byte-level encoding preserves these visible Latin-1 ranges.
            let visible = (33..=126).contains(&byte)
                || (161..=172).contains(&byte)
                || (174..=255).contains(&byte);
            let code = if visible {
                byte
            } else {
                let n = extension;
                extension += 1;
                n
            };
            mapping.insert(char::from_u32(code).unwrap(), byte as u8);
        }
        let size = tokenizer.get_vocab_size(true);
        let added = tokenizer.get_added_vocabulary();
        let mut data = Vec::with_capacity(size * 6);
        let mut offsets = Vec::with_capacity(size + 1);
        offsets.push(0);
        let mut special = vec![0u64; size.div_ceil(64)];
        for id in 0..size as u32 {
            let raw = tokenizer.id_to_token(id).unwrap_or_default();
            if added.is_special_token(&raw) {
                special[id as usize / 64] |= 1u64 << (id as usize % 64);
            }
            let token = raw.into_bytes();
            let decoded = match tokenizer.get_decoder() {
                Some(decoder) => decode_piece(decoder, token, &mapping)?,
                None => token,
            };
            data.extend_from_slice(&decoded);
            let end = u32::try_from(data.len()).map_err(|_| "vocabulary byte table overflow")?;
            offsets.push(end);
        }
        let contiguous_ids = tokenizer
            .get_vocab(true)
            .values()
            .all(|&id| (id as usize) < size);
        Ok(Self {
            data,
            offsets,
            special,
            pure_byte_level: Self::is_pure_byte_level(tokenizer) && contiguous_ids,
        })
    }

    pub fn pure_byte_level(&self) -> bool {
        self.pure_byte_level
    }

    pub fn is_special(&self, token: u32) -> bool {
        let idx = token as usize;
        self.special
            .get(idx / 64)
            .is_some_and(|word| word & (1u64 << (idx % 64)) != 0)
    }

    pub fn bytes_or_empty(&self, token: u32) -> &[u8] {
        let idx = token as usize;
        let Some(&start) = self.offsets.get(idx) else {
            return &[];
        };
        let Some(&end) = self.offsets.get(idx + 1) else {
            return &[];
        };
        &self.data[start as usize..end as usize]
    }

    pub fn get(&self, token: u32) -> Result<&[u8]> {
        let idx = token as usize;
        let start = *self
            .offsets
            .get(idx)
            .ok_or("token ID exceeds tokenizer vocabulary")?;
        let end = *self
            .offsets
            .get(idx + 1)
            .ok_or("token ID exceeds tokenizer vocabulary")?;
        Ok(&self.data[start as usize..end as usize])
    }
}

fn decode_piece(
    decoder: &DecoderWrapper,
    mut bytes: Vec<u8>,
    mapping: &std::collections::HashMap<char, u8>,
) -> Result<Vec<u8>> {
    match decoder {
        DecoderWrapper::Sequence(sequence) => {
            for decoder in sequence.get_decoders() {
                bytes = decode_piece(decoder, bytes, mapping)?;
            }
            Ok(bytes)
        }
        // These act on the stream; they do not change a token's own bytes.
        DecoderWrapper::Fuse(_) | DecoderWrapper::Strip(_) => Ok(bytes),
        DecoderWrapper::ByteFallback(_) => {
            if let Ok(token) = std::str::from_utf8(&bytes) {
                // Byte fallback tokens use the six-byte spelling "<0xHH>".
                if token.len() == 6 && token.starts_with("<0x") && token.ends_with('>') {
                    if let Ok(byte) = u8::from_str_radix(&token[3..5], 16) {
                        return Ok(vec![byte]);
                    }
                }
            }
            Ok(bytes)
        }
        DecoderWrapper::ByteLevel(_) => {
            let text = String::from_utf8(bytes)
                .map_err(|_| "byte-level decoder requires encoded Unicode pieces")?;
            let mut output = Vec::with_capacity(text.len());
            let mut all_mapped = true;
            for character in text.chars() {
                if let Some(&byte) = mapping.get(&character) {
                    output.push(byte);
                } else {
                    all_mapped = false;
                    break;
                }
            }
            Ok(if all_mapped { output } else { text.into_bytes() })
        }
        DecoderWrapper::Metaspace(space) => {
            let text = String::from_utf8(bytes)
                .map_err(|_| "metaspace precedes byte decoding")?;
            Ok(text.replace(space.get_replacement(), " ").into_bytes())
        }
        DecoderWrapper::WordPiece(piece) => {
            let text = String::from_utf8(bytes)
                .map_err(|_| "wordpiece requires Unicode pieces")?;
            Ok(text.strip_prefix(&piece.prefix).unwrap_or(&text)
                .as_bytes().to_vec())
        }
        DecoderWrapper::BPE(piece) => {
            let text = String::from_utf8(bytes)
                .map_err(|_| "BPE suffix decoding requires Unicode pieces")?;
            Ok(text.replace(&piece.suffix, " ").into_bytes())
        }
        _ => {
            let text = String::from_utf8(bytes)
                .map_err(|_| "text decoder follows a partial UTF-8 byte token")?;
            Ok(decoder.decode_chain(vec![text]).map_err(|e| e.to_string())?
                .concat().into_bytes())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::models::bpe::{BPE, Vocab};
    #[test]
    fn byte_level_and_byte_fallback_preserve_partial_utf8_and_sentencepiece_spaces() {
        for (pieces, decoder, expected) in [
            (
                vec!["ä", "¸", "Ġword"],
                serde_json::json!({
                    "type": "ByteLevel", "add_prefix_space": false,
                    "trim_offsets": false, "use_regex": false,
                }),
                vec![vec![0xe4], vec![0xb8], b" word".to_vec()],
            ),
            (
                vec!["<0xE4>", "<0xB8>", "▁word"],
                serde_json::json!({"type": "Sequence", "decoders": [
                    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                    {"type": "ByteFallback"}, {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0},
                ]}),
                vec![vec![0xe4], vec![0xb8], b" word".to_vec()],
            ),
        ] {
            let vocab: Vocab = pieces.iter().enumerate()
                .map(|(i, p)| ((*p).to_owned(), i as u32)).collect();
            let mut tokenizer = Tokenizer::new(
                BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap(),
            );
            tokenizer.with_decoder(Some(serde_json::from_value::<DecoderWrapper>(decoder).unwrap()));
            let bytes = VocabularyBytes::new(&tokenizer).unwrap();
            for (id, expected) in expected.iter().enumerate() {
                assert_eq!(bytes.get(id as u32).unwrap(), expected);
            }
        }
    }
}
