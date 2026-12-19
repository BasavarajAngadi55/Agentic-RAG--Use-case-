"""Open a GitHub Pull Request from the current branch into main via GitHub REST API."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request


def run_git(*args: str, input_text: str | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        input=input_text,
        text=True,
        capture_output=True,
        check=True,
    )
    return result.stdout.strip()


def get_github_repo() -> tuple[str, str]:
    remote_url = run_git("remote", "get-url", "origin")
    match = re.search(r"github\.com[:/]([^/]+)/([^/.]+)(?:\.git)?$", remote_url)
    if not match:
        raise RuntimeError(f"Could not parse GitHub owner/repo from origin URL: {remote_url}")
    return match.group(1), match.group(2)


def get_github_token() -> str:
    env_token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if env_token:
        return env_token.strip()

    cred_output = run_git(
        "credential",
        "fill",
        input_text="protocol=https\nhost=github.com\n\n",
    )
    for line in cred_output.splitlines():
        if line.startswith("password="):
            return line.split("=", 1)[1].strip()

    raise RuntimeError(
        "No GitHub token found. Set GITHUB_TOKEN or sign in via Git Credential Manager."
    )


def github_request(
    method: str,
    url: str,
    token: str,
    payload: dict | None = None,
) -> dict | list:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "novatech-agentic-rag-open-pr",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Open a GitHub Pull Request into main.")
    parser.add_argument("--base", default="main", help="Target base branch (default: main)")
    parser.add_argument("--title", default=None, help="Pull Request title (defaults to latest commit)")
    parser.add_argument("--body", default=None, help="Pull Request description")
    args = parser.parse_args()

    branch = run_git("rev-parse", "--abbrev-ref", "HEAD")
    if branch == args.base:
        print(f"Error: You are on '{args.base}'. Switch to a working branch (e.g. 'dev') first.")
        return 1

    owner, repo = get_github_repo()
    token = get_github_token()

    # Check if an open PR already exists for this branch -> base
    pulls_url = f"https://api.github.com/repos/{owner}/{repo}/pulls"
    existing = github_request(
        "GET",
        f"{pulls_url}?state=open&head={owner}:{branch}&base={args.base}",
        token,
    )
    if existing:
        pr = existing[0]
        print(f"Pull Request already open (#{pr['number']}): {pr['html_url']}")
        return 0

    title = args.title or run_git("log", "-1", "--pretty=%s")
    commits = run_git("log", f"origin/{args.base}..HEAD", "--pretty=format:- %s (`%h`)")
    body = args.body or f"## Pull Request (`{branch}` -> `{args.base}`)\n\n### Commits\n{commits}\n"

    try:
        pr = github_request(
            "POST",
            pulls_url,
            token,
            payload={
                "title": title,
                "head": branch,
                "base": args.base,
                "body": body,
            },
        )
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        print(f"GitHub API error ({exc.code}): {error_body}", file=sys.stderr)
        return 1

    print(f"Pull Request created (#{pr['number']}): {pr['html_url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
