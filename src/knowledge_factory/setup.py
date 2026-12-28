"""`kf setup`: connect every coding agent on this machine to the factory in one step.

For each agent it finds (Claude Code, Codex, OpenCode; T3 Code runs these, so it is covered), it
adds the factory's MCP server (flag, recall, remember, share, approve) and LangChain's own tracing
plugin, so the person's chats reach LangSmith. After that, everything is done by asking the agent.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from .config import HOME
from .models import DEFAULT

SERVER = "knowledge-factory"
PLAN_CLI = {"claude-code": "claude", "codex": "codex", "cursor": "cursor-agent"}
CLAUDE_MARKET = ("langchain-ai/langsmith-claude-code-plugins", "langsmith-tracing@langsmith-claude-code-plugins")
CODEX_MARKET = ("langchain-ai/langsmith-codex-plugins", "tracing@langsmith-codex-plugins")
OPENCODE_PLUGIN = "@langchain/langsmith-opencode"


def _merge_json(path: Path, update: dict, dry: bool) -> None:
    data = json.loads(path.read_text()) if path.exists() else {}
    for k, v in update.items():
        data[k] = {**data[k], **v} if isinstance(v, dict) and isinstance(data.get(k), dict) else v
    if not dry:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n")
        path.chmod(0o600)


def _run(cmd: list[str], dry: bool, log: list[str]) -> bool:
    log.append("$ " + " ".join(cmd))
    if dry:
        return True
    done = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False)
    if done.returncode != 0:
        tail = (done.stderr or done.stdout).strip().splitlines()
        log.append(f"  (failed: {tail[-1][:200] if tail else 'no output'})")
    return done.returncode == 0


def set_env(text: str, values: dict[str, str], drop: tuple[str, ...] = ()) -> str:
    """Set or drop keys in the [env] table of a kf.toml, leaving every other line as it is."""
    lines = text.splitlines()
    if "[env]" not in (ln.strip() for ln in lines):
        lines += ["", "[env]"]
    start = next(i for i, ln in enumerate(lines) if ln.strip() == "[env]")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].strip().startswith("[")), len(lines))
    kept = [ln for ln in lines[start + 1:end] if ln.split("=")[0].strip() not in drop]
    lines[start + 1:end] = kept
    end = start + 1 + len(kept)
    for k, v in values.items():
        row = f"{k} = {json.dumps(v)}"
        hit = next((i for i in range(start + 1, end) if lines[i].split("=")[0].strip() == k), None)
        if hit is None:
            lines.insert(end, row)
            end += 1
        else:
            lines[hit] = row
    return "\n".join(lines).strip() + "\n"


def write_config(email: str, key: str, endpoint: str, company: str, dry: bool, log: list[str]) -> str:
    """Write kf.toml and return the model the nightly run will use."""
    path = HOME / "kf.toml"
    text = path.read_text() if path.exists() else f'hub_prefix = "{company or "company"}"\n'
    if company:
        text = "\n".join(f'hub_prefix = "{company}"' if ln.startswith("hub_prefix") else ln
                         for ln in text.splitlines()) + "\n"
    env = {"KF_PERSON": email, "KF_TRACE_PERSON": email, "KF_TRACE_PROJECTS": "claude-code,codex,opencode"}
    if key:
        env |= {"LANGSMITH_API_KEY": key, "LANGSMITH_ENDPOINT": endpoint, "KF_STORE": "langsmith", "KF_CHAT_SOURCE": "auto"}
    else:
        env |= {"KF_STORE": "local", "KF_CHAT_SOURCE": "local"}
    plan = next((a for a, cli in PLAN_CLI.items() if shutil.which(cli)), None)
    if "KF_MODEL" not in tomllib.loads(text).get("env", {}) and plan:
        env["KF_MODEL"] = plan  # the nightly run uses the person's own agent plan, not a small local model
    text = set_env(text, env, drop=() if key else ("LANGSMITH_API_KEY", "LANGSMITH_ENDPOINT"))
    model = tomllib.loads(text)["env"].get("KF_MODEL", DEFAULT)  # never write a file that does not parse
    log.append(f"wrote {path} (your label, {"your LangSmith" if key else "kept on this computer"}, model {model})")
    if not dry:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o600)
    return model


def can_run(model: str) -> bool:
    """Whether this machine has the agent or the model package the model needs."""
    kind, colon, _ = model.partition(":")
    if kind in PLAN_CLI:
        return shutil.which(PLAN_CLI[kind]) is not None
    package = {"azure_openai": "openai", "bedrock": "aws", "bedrock_converse": "aws", "anthropic_bedrock": "aws"}
    return not colon or importlib.util.find_spec(f"langchain_{package.get(kind, kind)}") is not None


def stop_tracing(key: str, dry: bool, log: list[str]) -> None:
    """Turn off each agent's tracing that the factory set up: it has the saved key, or every field the
    factory writes, whatever the key. Other tracing, and the person's other settings, stay as they are."""
    for folder, project in ((".claude", "claude-code"), (".codex", "codex"), (".config/opencode", "opencode")):
        path = Path.home() / folder / "langsmith.json"
        data = json.loads(path.read_text()) if path.exists() else {}
        meta = data.get("metadata") or {}
        ours = data.get("project") == project and data.get("api_key") and data.get("api_url") and meta.get("user")
        if data.get("api_key") != key and not ours:
            continue
        for k in ("api_key", "api_url", "project", "metadata"):
            data.pop(k, None)
        meta.pop("user", None)
        data |= {"enabled": False} | ({"metadata": meta} if meta else {})
        if not dry:
            path.write_text(json.dumps(data, indent=2) + "\n")
        log.append(f"wrote {path} (tracing off)")
        cfg = path.with_name("opencode.json")
        if cfg.exists():
            conf = json.loads(cfg.read_text())
            conf["plugins"] = [p for p in conf.get("plugins", [])
                               if p not in (OPENCODE_PLUGIN, {"package": OPENCODE_PLUGIN})]
            if not dry:
                cfg.write_text(json.dumps(conf, indent=2) + "\n")
            log.append(f"wrote {cfg} (tracing plugin removed)")


def tracing_file(email: str, key: str, endpoint: str, project: str) -> dict:
    return {"enabled": True, "api_key": key, "api_url": endpoint, "project": project, "metadata": {"user": email}}


def claude(email: str, key: str, endpoint: str, dry: bool, log: list[str]) -> None:
    server = [sys.executable, "-m", "knowledge_factory.cli", "flag-server"]
    _run(["claude", "mcp", "remove", "-s", "user", SERVER], dry, [])
    _run(["claude", "mcp", "add", "-s", "user", SERVER, "-e", "KF_AGENT_NAME=claude-code", "-e",
          f"KF_PERSON={email}", "--", *server], dry, log)
    if not key:
        return
    _run(["claude", "plugin", "marketplace", "add", CLAUDE_MARKET[0]], dry, log)
    _run(["claude", "plugin", "install", CLAUDE_MARKET[1]], dry, log)
    _merge_json(Path.home() / ".claude" / "langsmith.json", tracing_file(email, key, endpoint, "claude-code"), dry)
    log.append("wrote ~/.claude/langsmith.json (tracing on)")


def codex(email: str, key: str, endpoint: str, dry: bool, log: list[str]) -> None:
    server = [sys.executable, "-m", "knowledge_factory.cli", "flag-server"]
    _run(["codex", "mcp", "remove", SERVER], dry, [])
    _run(["codex", "mcp", "add", SERVER, "--env", "KF_AGENT_NAME=codex", "--env", f"KF_PERSON={email}",
          "--", *server], dry, log)
    if not key:
        return
    _run(["codex", "plugin", "marketplace", "add", CODEX_MARKET[0]], dry, log)
    _run(["codex", "plugin", "add", CODEX_MARKET[1]], dry, log)
    _merge_json(Path.home() / ".codex" / "langsmith.json", tracing_file(email, key, endpoint, "codex"), dry)
    log.append("wrote ~/.codex/langsmith.json (tracing on; Codex asks you once to trust its hooks: /hooks)")


def opencode(email: str, key: str, endpoint: str, dry: bool, log: list[str]) -> None:
    home = Path.home() / ".config" / "opencode"
    cfg = home / "opencode.json"
    data = json.loads(cfg.read_text()) if cfg.exists() else {"$schema": "https://opencode.ai/config.json"}
    server = {"type": "local", "command": [sys.executable, "-m", "knowledge_factory.cli", "flag-server"],
              "environment": {"KF_AGENT_NAME": "opencode", "KF_PERSON": email}}
    mcp = data.setdefault("mcp", {})
    (mcp.setdefault("servers", {}) if "servers" in mcp else mcp)[SERVER] = server
    plugins = data.setdefault("plugins", [])
    if key and OPENCODE_PLUGIN not in plugins and {"package": OPENCODE_PLUGIN} not in plugins:
        plugins.append(OPENCODE_PLUGIN)
    if not dry:
        home.mkdir(parents=True, exist_ok=True)
        cfg.write_text(json.dumps(data, indent=2) + "\n")
    log.append(f"wrote {cfg} (factory server)")
    if not key:
        return
    _merge_json(home / "langsmith.json", tracing_file(email, key, endpoint, "opencode"), dry)
    log.append("wrote ~/.config/opencode/langsmith.json (tracing on)")


AGENTS = {"claude": claude, "codex": codex, "opencode": opencode}
LABEL = "com.knowledge-factory.nightly"


def nightly(dry: bool, log: list[str], hour: int = 3, minute: int = 17) -> None:
    """Run `kf run` every night: launchd on macOS, cron elsewhere. Output goes to ~/.knowledge-factory/nightly.log.
    The job keeps this shell's PATH, so it finds the agent CLIs (claude, codex, cursor-agent) the run calls."""
    from shlex import quote
    from xml.sax.saxutils import escape

    kf = str(Path(sys.executable).with_name("kf"))
    out = HOME / "nightly.log"
    path = os.environ.get("PATH", "")
    if sys.platform == "darwin":
        plist = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
        body = (f'<?xml version="1.0" encoding="UTF-8"?>\n<plist version="1.0"><dict><key>Label</key><string>{LABEL}</string>'
                f'<key>ProgramArguments</key><array><string>{kf}</string><string>run</string></array>'
                f'<key>StartCalendarInterval</key><dict><key>Hour</key><integer>{hour}</integer><key>Minute</key>'
                f'<integer>{minute}</integer></dict><key>StandardOutPath</key><string>{out}</string>'
                f'<key>StandardErrorPath</key><string>{out}</string>'
                f'<key>EnvironmentVariables</key><dict><key>PATH</key><string>{escape(path)}</string></dict></dict></plist>\n')
        log.append(f"wrote {plist} (kf run nightly at {hour:02d}:{minute:02d})")
        if not dry:
            plist.parent.mkdir(parents=True, exist_ok=True)
            plist.write_text(body)
            _run(["launchctl", "unload", str(plist)], dry, [])
            _run(["launchctl", "load", str(plist)], dry, log)
    else:
        line = f"{minute} {hour} * * * PATH={quote(path)} {kf} run >> {out} 2>&1"
        log.append(f"cron: {line}")
        if not dry:
            cur = subprocess.run(["crontab", "-l"], capture_output=True, text=True, check=False).stdout
            keep = "".join(ln + "\n" for ln in cur.splitlines() if f"{kf} run" not in ln)
            subprocess.run(["crontab", "-"], input=keep + line + "\n", text=True, check=False)


def setup(email: str, key: str = "", endpoint: str = "https://api.smith.langchain.com", company: str = "",
          only: list[str] | None = None, dry: bool = False, run_nightly: bool = False) -> list[str]:
    log: list[str] = []
    config = HOME / "kf.toml"
    saved = tomllib.loads(config.read_text()).get("env", {}).get("LANGSMITH_API_KEY") if config.exists() else None
    if saved and not key:  # switching to this computer only; done first, while the key is still saved
        stop_tracing(saved, dry, log)
    model = write_config(email, key, endpoint, company, dry, log)
    found = [a for a in (only or AGENTS) if shutil.which(a)]
    for name in found:
        log.append(f"-- {name}")
        AGENTS[name](email, key, endpoint, dry, log)
    if not found:
        log.append("No Claude Code, Codex or OpenCode found on this machine.")
    if run_nightly and can_run(model):
        nightly(dry, log)
    elif run_nightly:
        log.append(f"The nightly run is NOT scheduled: nothing here can run it with the model {model}. Install "
                   "Claude Code, Codex or Cursor, or that model's LangChain package, then run setup again with --nightly.")
    os.environ.setdefault("KF_PERSON", email)
    if dry:
        return [ln.replace("wrote ", "would write ", 1) for ln in log] + ["Dry run: nothing was changed."]
    log.append("Done. Ask your agent: \"what does the knowledge factory know about me?\" "
               "or \"share my <skill> with team:<name>\".")
    return log
