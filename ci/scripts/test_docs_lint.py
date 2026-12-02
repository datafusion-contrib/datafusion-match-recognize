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

"""Regression tests for repository paths and links in documentation."""

from __future__ import annotations

import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import docs_lint


class DocsLintTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mr-docs-lint-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.git("init", "-q")
        self.write("docs/site/.gitignore", "build/\n.venv/\n")
        self.page = self.write("docs/site/README.md", "# Site\n")
        self.git("add", ".")
        patch = mock.patch.object(docs_lint, "REPO_ROOT", self.root)
        patch.start()
        self.addCleanup(patch.stop)
        self.clear_caches()
        self.addCleanup(self.clear_caches)

    def git(self, *args):
        return subprocess.run(
            ["git", *args], cwd=self.root, check=True, capture_output=True, text=True
        )

    def write(self, rel, text="example\n"):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    @staticmethod
    def clear_caches():
        docs_lint.repo_paths.cache_clear()
        docs_lint.is_git_ignored.cache_clear()

    def test_ignored_backtick_paths_do_not_depend_on_build_artifacts(self):
        text = "`docs/site/.venv` and `docs/site/build/html/index.html`"
        self.assertEqual(docs_lint.lint_backtick_paths(self.page, text), [])
        self.write("docs/site/.venv/bin/python")
        self.write("docs/site/build/html/index.html")
        self.clear_caches()
        self.assertEqual(docs_lint.lint_backtick_paths(self.page, text), [])

    def test_directory_only_ignore_rule_accepts_absent_directory(self):
        self.assertFalse((self.root / "docs/site/.venv").exists())
        probe = subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", "docs/site/.venv"],
            cwd=self.root,
        )
        self.assertEqual(probe.returncode, 1)
        self.assertTrue(docs_lint.is_git_ignored("docs/site/.venv"))

    def test_links_to_ignored_artifacts_are_always_broken(self):
        text = "[build](build/html/index.html) and [env](.venv)"
        before = docs_lint.lint_links(self.page, text)
        self.assertEqual(len(before), 2)
        self.write("docs/site/.venv/bin/python")
        self.write("docs/site/build/html/index.html")
        self.clear_caches()
        self.assertEqual(docs_lint.lint_links(self.page, text), before)

    def test_missing_tracked_path_is_flagged_in_backticks_and_links(self):
        tracked = self.write("docs/removed.md")
        self.git("add", "docs/removed.md")
        tracked.unlink()
        self.assertIn("docs/removed.md", docs_lint.repo_paths())
        self.assertEqual(
            len(docs_lint.lint_backtick_paths(self.page, "`docs/removed.md`")), 1
        )
        self.assertEqual(
            len(docs_lint.lint_links(self.page, "[removed](../removed.md)")), 1
        )

    def test_existing_tracked_and_untracked_paths_are_accepted(self):
        self.write("docs/new page.md")
        self.assertEqual(
            docs_lint.lint_backtick_paths(
                self.page, "`docs/site/README.md` and `docs/new page.md`"
            ),
            [],
        )
        self.assertEqual(
            docs_lint.lint_links(
                self.page, "[tracked](README.md#section) and [new](../new page.md)"
            ),
            [],
        )

    def test_existing_directories_with_repo_files_are_accepted(self):
        self.assertEqual(docs_lint.lint_backtick_paths(self.page, "`docs/site/`"), [])
        self.assertEqual(docs_lint.lint_links(self.page, "[parent](../)"), [])

    def test_links_to_existing_paths_outside_the_checkout_are_broken(self):
        targets = ("../../../", self.root.parent.as_posix())
        for target in targets:
            with self.subTest(target=target):
                issues = docs_lint.lint_links(self.page, f"[outside]({target})")
                self.assertEqual(len(issues), 1)

    def test_existing_checkout_files_require_relative_links(self):
        self.assertEqual(docs_lint.lint_links(self.page, "[local](README.md)"), [])
        self.assertEqual(
            len(docs_lint.lint_links(self.page, f"[absolute]({self.page.as_posix()})")),
            1,
        )

    def test_ignored_symlink_cannot_make_a_link_valid(self):
        target = self.write("docs/target.md")
        self.write("docs/site/.gitignore", "build/\n.venv/\nignored.md\n")
        (self.page.parent / "ignored.md").symlink_to(target)
        self.assertEqual(
            len(docs_lint.lint_links(self.page, "[ignored](ignored.md)")), 1
        )
        self.assertEqual(
            docs_lint.lint_backtick_paths(self.page, "`docs/site/ignored.md`"), []
        )

    def test_unknown_paths_are_flagged(self):
        self.assertEqual(
            len(docs_lint.lint_backtick_paths(self.page, "`docs/no_such_page.md`")), 1
        )
        self.assertEqual(
            len(docs_lint.lint_links(self.page, "[missing](../no_such_page.md)")), 1
        )

    def test_markdown_inventory_preserves_names_and_excludes_nonfiles(self):
        names = ["docs/line\nbreak.md", " leading.md", 'docs/café "notes".md']
        pages = [self.write(name) for name in names]
        self.git("add", names[0])
        removed = self.write("docs/deleted.md")
        self.git("add", "docs/deleted.md")
        removed.unlink()
        self.write("docs/site/build/ignored.md")
        self.write("docs/directory.md/input.txt")
        self.write("docs/not-markdown.txt")
        self.assertEqual(
            docs_lint.worktree_markdown_files(), sorted([self.page, *pages])
        )

    def test_repo_path_cache_can_be_reset_after_worktree_changes(self):
        self.assertNotIn("docs/new.md", docs_lint.repo_paths())
        self.write("docs/new.md")
        self.assertNotIn("docs/new.md", docs_lint.repo_paths())
        self.clear_caches()
        self.assertIn("docs/new.md", docs_lint.repo_paths())

    def test_ignore_cache_can_be_reset_after_rule_changes(self):
        self.assertFalse(docs_lint.is_git_ignored("docs/generated"))
        self.write("docs/.gitignore", "generated/\n")
        self.assertFalse(docs_lint.is_git_ignored("docs/generated"))
        self.clear_caches()
        self.assertTrue(docs_lint.is_git_ignored("docs/generated"))

    def test_main_resets_caches_between_runs(self):
        self.page.write_text("[new](../new.md)\n")
        with mock.patch.object(docs_lint, "workspace_datafusion_major", return_value=55):
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(docs_lint.main(), 1)
                    self.write("docs/new.md")
                    self.assertEqual(docs_lint.main(), 0)

    def test_existing_external_and_fragment_links_keep_their_behavior(self):
        self.assertEqual(
            docs_lint.lint_links(
                self.page,
                "[web](https://example.com) [mail](mailto:test@example.com) [here](#here)",
            ),
            [],
        )

    def test_code_fences_require_a_matching_closing_line(self):
        for opening, nonclosing in (
            ("```sql", "```text"),
            ("````sql", "```"),
            ("```sql", "~~~"),
            ("~~~sql", "```"),
        ):
            with self.subTest(opening=opening, nonclosing=nonclosing):
                issues = docs_lint.lint_code_fences(
                    self.page,
                    f"# Examples\n\n{opening}\nSELECT 1;\n{nonclosing}\n## Result\n",
                )
                self.assertEqual(
                    issues, ["docs/site/README.md:3: unmatched fenced code block markers"]
                )

    def test_code_fences_allow_longer_closers_and_literal_backticks(self):
        for text in (
            "```sql\nSELECT '```';\n```\n",
            "Use `` ``` `` to start a code fence.\n",
            "```literal``` begins this paragraph.\n",
            "    ```\n",
            "  ````markdown\n```text\nAn inner example\n```\n  ````` \t\n",
            "~~~markdown\n```\n~~~~\n",
        ):
            with self.subTest(text=text):
                self.assertEqual(docs_lint.lint_code_fences(self.page, text), [])

    def test_code_fences_ignore_markers_inside_html_comment_blocks(self):
        text = (
            "# Examples\n\n<!-- Draft SQL example\n\n"
            "````sql\nSELECT 1;\n-->\n\n"
            "```sql\nSELECT 2;\n```\n"
        )
        self.assertEqual(docs_lint.lint_code_fences(self.page, text), [])

    def test_html_comments_do_not_hide_unmatched_fences(self):
        for example in (
            "<!-- Hidden draft\n````sql\nSELECT 1;\n-->",
            "<!-- One-line note -->",
            "```text\n<!--\n```",
            "- <!-- List draft\n  ```sql\n  SELECT 1;",
        ):
            with self.subTest(example=example):
                text = f"{example}\n\n```sql\nSELECT 2;\n"
                number = example.count("\n") + 3
                self.assertEqual(
                    docs_lint.lint_code_fences(self.page, text),
                    [
                        f"docs/site/README.md:{number}: unmatched fenced code block markers"
                    ],
                )

    def test_code_fences_support_list_items(self):
        for text in (
            "- ```sql\n  SELECT 1;\n  ```\n",
            "1. ~~~sql\n   SELECT 1;\n   ~~~\n",
            "- Outer item\n  - ````markdown\n"
            "    ```sql\n    SELECT 1;\n    ```\n    ````\n",
            "- List introduction\n\n  10. Nested item\n\n"
            "      ```sql\n      SELECT 1;\n      ```\n",
            "- - ```sql\n    SELECT 1;\n    ```\n",
            "- List introduction\n\n  ```sql\n  SELECT 1;\n",
        ):
            with self.subTest(text=text):
                self.assertEqual(docs_lint.lint_code_fences(self.page, text), [])

    def test_list_fence_does_not_hide_an_unmatched_top_level_fence(self):
        for example in (
            "- ```sql\n  SELECT 1;\n  ```\n",
            "- List introduction\n\n  ````sql\n  SELECT 1;\n  ```\n",
        ):
            with self.subTest(example=example):
                text = f"{example}\n```sql\nSELECT 2;\n"
                number = example.count("\n") + 2
                self.assertEqual(
                    docs_lint.lint_code_fences(self.page, text),
                    [
                        f"docs/site/README.md:{number}: unmatched fenced code block markers"
                    ],
                )

    def test_indented_code_can_contain_literal_fences(self):
        for text in (
            "    - ```sql\n",
            "- List introduction\n\n      ```\n",
            "- - -\n\n    ```\n",
        ):
            with self.subTest(text=text):
                self.assertEqual(docs_lint.lint_code_fences(self.page, text), [])

    def test_datafusion_release_references_flag_older_majors_only(self):
        self.assertEqual(
            len(docs_lint.lint_datafusion_release_references(self.page, "DataFusion 55", 56)),
            1,
        )
        self.assertEqual(
            docs_lint.lint_datafusion_release_references(self.page, "DataFusion 56", 56),
            [],
        )
        self.assertEqual(
            docs_lint.lint_datafusion_release_references(self.page, "DataFusion 57", 56),
            [],
        )

    def test_other_documentation_rules_remain_active(self):
        self.assertEqual(
            len(docs_lint.lint_datafusion_release_references(self.page, "DataFusion 54", 55)),
            1,
        )


if __name__ == "__main__":
    unittest.main()
