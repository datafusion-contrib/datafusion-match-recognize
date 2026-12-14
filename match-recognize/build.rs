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

fn main() -> std::io::Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "substrait")]
    {
        use std::{env, fs, path::PathBuf};

        println!("cargo:rerun-if-changed=proto/match_recognize.proto");
        println!("cargo:rerun-if-env-changed=PROTOC");
        let imports = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("substrait.pb");
        fs::write(&imports, substrait::proto::FILE_DESCRIPTOR_SET)?;
        prost_build::Config::new()
            .extern_path(".substrait", "::datafusion_substrait::substrait::proto")
            .protoc_arg(format!("--descriptor_set_in={}", imports.display()))
            // Keep the generated oneof, but use our bounded Message implementation
            // for its enclosing struct. extern_path would skip both.
            .message_attribute("SourceExpression", "#[cfg(any())]")
            .compile_protos(&["proto/match_recognize.proto"], &["proto"])?;
    }
    Ok(())
}
