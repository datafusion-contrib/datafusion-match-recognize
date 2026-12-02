#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/) Copyright 2025-Present Datadog, Inc.

"""Check workspace license metadata and evaluate Cargo dependency SPDX expressions."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Collection
from dataclasses import dataclass


ALLOWED_LICENSES = frozenset({
    "0BSD",
    "Apache-2.0",
    "Apache-2.0 WITH LLVM-exception",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "BSL-1.0",
    "CC0-1.0",
    "ISC",
    "MIT",
    "MIT-0",
    "Unicode-3.0",
    "Unlicense",
    "Zlib",
    "bzip2-1.0.6",
})

RESERVED_TOKENS = frozenset({"(", ")", "/", "AND", "OR", "WITH"})
TOKEN_RE = re.compile(r"\s*(?:([()/])|([A-Za-z0-9][A-Za-z0-9.-]*\+?)|(\S))")
WORKSPACE_LICENSE = "Apache-2.0"


@dataclass(frozen=True)
class LicenseIssue:
    package: str
    version: str
    message: str


def cargo_metadata() -> dict:
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--locked"],
        text=True,
    )
    return json.loads(metadata)


def tokenize_spdx(expression: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    for match in TOKEN_RE.finditer(expression):
        punct, ident, bad = match.groups()
        if bad is not None:
            raise ValueError(
                f"unexpected character {bad!r} in SPDX expression {expression!r}"
            )
        tokens.append(punct or ident)
        pos = match.end()
    if expression[pos:].strip():
        raise ValueError(f"malformed SPDX expression {expression!r}")
    if not tokens:
        raise ValueError("empty SPDX license expression")
    return tokens


class _SpdxParser:
    def __init__(self, tokens: list[str], allowed: Collection[str]) -> None:
        self.tokens = tokens
        self.allowed = allowed
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self) -> str:
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def parse(self) -> bool:
        result = self.parse_or()
        if self.peek() is not None:
            raise ValueError(f"unexpected token {self.peek()!r}")
        return result

    def parse_or(self) -> bool:
        result = self.parse_and()
        while self.peek() in {"OR", "/"}:
            self.consume()
            right = self.parse_and()
            result = result or right
        return result

    def parse_and(self) -> bool:
        result = self.parse_primary()
        while self.peek() == "AND":
            self.consume()
            right = self.parse_primary()
            result = result and right
        return result

    def parse_primary(self) -> bool:
        token = self.peek()
        if token is None:
            raise ValueError("unexpected end of SPDX expression")
        if token == "(":
            self.consume()
            result = self.parse_or()
            if self.peek() != ")":
                raise ValueError("missing closing ')'")
            self.consume()
            return result
        if token in RESERVED_TOKENS:
            raise ValueError(f"unexpected token {token!r}")
        license_id = self.consume()
        if self.peek() == "WITH":
            self.consume()
            exception_id = self.peek()
            if (
                exception_id is None
                or exception_id in RESERVED_TOKENS
                or exception_id.endswith("+")
            ):
                raise ValueError(
                    f"expected license exception after WITH, got {exception_id!r}"
                )
            self.consume()
            return f"{license_id} WITH {exception_id}" in self.allowed
        return license_id in self.allowed


def evaluate_license_expression(
    expression: str, allowed: Collection[str] = ALLOWED_LICENSES
) -> bool:
    """Parse and evaluate an SPDX license expression against allowed licenses."""
    return _SpdxParser(tokenize_spdx(expression), allowed).parse()


def validate_package(package: dict, workspace_members: set[str]) -> list[LicenseIssue]:
    package_name = package["name"]
    package_version = package["version"]
    license_expr = package.get("license")
    issues: list[LicenseIssue] = []

    if not isinstance(license_expr, str) or not license_expr.strip():
        issues.append(
            LicenseIssue(package_name, package_version, "missing license metadata")
        )
        return issues

    if package["id"] in workspace_members and license_expr != WORKSPACE_LICENSE:
        issues.append(
            LicenseIssue(
                package_name,
                package_version,
                f"workspace package uses {license_expr!r}, expected {WORKSPACE_LICENSE!r}",
            )
        )

    try:
        approved = evaluate_license_expression(license_expr)
    except ValueError as err:
        issues.append(
            LicenseIssue(
                package_name,
                package_version,
                f"malformed license expression {license_expr!r}: {err}",
            )
        )
    else:
        if not approved:
            issues.append(
                LicenseIssue(
                    package_name,
                    package_version,
                    f"license expression {license_expr!r} is not satisfied by allowed licenses",
                )
            )

    return issues


def main() -> int:
    metadata = cargo_metadata()
    workspace_members = set(metadata["workspace_members"])
    issues: list[LicenseIssue] = []

    for package in sorted(
        metadata["packages"], key=lambda item: (item["name"], item["version"])
    ):
        issues.extend(validate_package(package, workspace_members))

    if issues:
        print("License policy check failed:", file=sys.stderr)
        for issue in issues:
            print(
                f"- {issue.package} {issue.version}: {issue.message}",
                file=sys.stderr,
            )
        return 1

    print(
        f"License policy check passed for {len(metadata['packages'])} Cargo packages."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
