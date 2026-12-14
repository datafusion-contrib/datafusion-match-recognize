// Licensed under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.
//
// This product includes software developed at Datadog (https://www.datadoghq.com/) Copyright 2025-Present Datadog, Inc.

use prost::bytes::{Buf, BufMut};
use prost::encoding::{DecodeContext, WireType};
use prost::{DecodeError, Message};

include!(concat!(
    env!("OUT_DIR"),
    "/io.github.datafusion_contrib.match_recognize.v0.rs"
));

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SourceExpression {
    pub kind: Option<source_expression::Kind>,
}

impl Message for SourceExpression {
    fn encode_raw(&self, buf: &mut impl BufMut) {
        if let Some(kind) = &self.kind {
            kind.encode(buf);
        }
    }

    fn merge_field(
        &mut self,
        tag: u32,
        wire_type: WireType,
        buf: &mut impl Buf,
        ctx: DecodeContext,
    ) -> Result<(), DecodeError> {
        // Keep these tags in sync with SourceExpression.kind in the schema.
        // Calls, CASE and IN lists also need a budget for repeated fields.
        match tag {
            1 | 3..=17 => {
                let _scope = super::wire::ExpressionScope::enter()?;
                if matches!(tag, 6 | 8 | 11 | 14)
                    && wire_type == WireType::LengthDelimited
                {
                    let mut peek = buf.chunk();
                    if let Ok(len) = prost::encoding::decode_varint(&mut peek)
                        && let Ok(len) = usize::try_from(len)
                        && len <= peek.len()
                    {
                        super::wire::charge_wire_fields(&peek[..len])?;
                    }
                }
                source_expression::Kind::merge(
                    &mut self.kind,
                    tag,
                    wire_type,
                    buf,
                    DecodeContext::default(),
                )
                .map_err(|mut error| {
                    error.push("SourceExpression", "kind");
                    error
                })
            }
            _ => prost::encoding::skip_field(wire_type, tag, buf, ctx),
        }
    }

    fn encoded_len(&self) -> usize {
        self.kind
            .as_ref()
            .map_or(0, source_expression::Kind::encoded_len)
    }

    fn clear(&mut self) {
        self.kind = None;
    }
}
