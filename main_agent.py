"""
OpenClaw × HST 自动化流水线 Agent
===================================
架构说明：
  - 大模型后端：本地 Ollama（glm-4.7-flash），通过 OpenAI-compatible API 调用
  - 本体论注入：将 hst_ontology.json 注入 system prompt，严格约束 ZP 等参数
  - 技能路由（OpenClaw 模式）：LLM 通过标准 tool_calls 决策调用哪个 Skill
  - 本体验证层：执行前对 LLM 给出的 zp 值与本体做二次校验并自动修正
  - 交互模式：支持多轮自然语言对话
"""

import json
import os
import sys

import httpx
from openai import OpenAI

# 将 skills 目录加入路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'skills'))
from tools import (
    download_hst_data,
    run_photometry,
    plot_magnitude_distribution,
    plot_color_magnitude_diagram,
    compute_astrometry,
    open_image,
)

# ─────────────────────────────────────────────
# 配置：本地 Ollama 服务
# ─────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434/v1"
MODEL_NAME      = "glm-4.7-flash"   # 与 ollama list 中的名称一致

# 为本地 Ollama 创建专用 httpx 客户端，强制绕过系统代理。
# 这样无论终端里设置了什么代理（包括 socks:// 裸协议），都不会影响本地连接。
_local_http_client = httpx.Client(
    proxy=None,          # 不使用任何代理
    trust_env=False,     # 忽略 ALL_PROXY / HTTPS_PROXY 等环境变量
)

client = OpenAI(
    base_url=OLLAMA_BASE_URL,
    api_key="ollama",
    http_client=_local_http_client,
)

ONTOLOGY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "ontology", "hst_ontology.json")

# ─────────────────────────────────────────────
# 工具定义（OpenAI Function Calling 格式）
# ─────────────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "download_hst_data",
            "description": (
                "从 MAST 档案馆下载指定目标、仪器、滤镜的 HST FITS 图像数据。"
                "若网络不可达则自动生成模拟数据。"
                "这是流水线的第一步，必须在测光之前调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target":      {"type": "string", "description": "目标天体名称，如 NGC1850、M31"},
                    "instrument":  {"type": "string", "description": "HST 仪器名，如 WFC3_UVIS 或 ACS_WFC"},
                    "filter_name": {"type": "string", "description": "滤镜名称，如 F814W、F438W"},
                },
                "required": ["target", "instrument", "filter_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_photometry",
            "description": (
                "对 FITS 图像执行 DAOFind 源检测 + 圆形孔径测光，将结果写入 CSV 星表。"
                "zp（零点）值必须严格从本体论中查找，不可猜测。"
                "需在 download_hst_data 之后调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target":      {"type": "string", "description": "目标天体名称"},
                    "filter_name": {"type": "string", "description": "滤镜名称"},
                    "zp":          {"type": "number", "description": "流量零点，必须从本体中获取，不可假设"},
                },
                "required": ["target", "filter_name", "zp"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "plot_magnitude_distribution",
            "description": "绘制单波段星等分布直方图（PNG）。需在 run_photometry 之后调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "target":      {"type": "string", "description": "目标天体名称"},
                    "filter_name": {"type": "string", "description": "滤镜名称"},
                },
                "required": ["target", "filter_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "plot_color_magnitude_diagram",
            "description": (
                "交叉匹配两个波段的测光星表，绘制颜色-星等图（CMD）。"
                "需要两个波段均已完成测光。"
                "blue_filter 为蓝端滤镜（短波长），red_filter 为红端滤镜（长波长）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target":       {"type": "string", "description": "目标天体名称"},
                    "blue_filter":  {"type": "string", "description": "蓝色波段滤镜，如 F438W"},
                    "red_filter":   {"type": "string", "description": "红色波段滤镜，如 F814W"},
                },
                "required": ["target", "blue_filter", "red_filter"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "compute_astrometry",
            "description": (
                "从 HST FITS 文件的 WCS 头信息中提取天体测量参数，"
                "将测光星表中所有源的像素坐标转换为赤经（RA）/赤纬（Dec），"
                "就地更新 CSV 星表（新增 ra、dec 列），并生成两张图：\n"
                "  1. 天区分布图（RA/Dec 散点图，按星等着色）\n"
                "  2. 图像叠加图（ZScale 显示 + 圆圈标注每个探测源）\n"
                "必须在 run_photometry 之后调用；\n"
                "运行此技能后，plot_color_magnitude_diagram 将自动改用天球坐标匹配，"
                "精度更高、不受两次观测之间微小指向偏差影响。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target":      {"type": "string", "description": "目标天体名称"},
                    "filter_name": {"type": "string", "description": "滤镜名称"},
                },
                "required": ["target", "filter_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "open_image",
            "description": (
                "在系统默认图片查看器中打开已生成的 PNG 图片。"
                "支持模糊关键词匹配：可用 'cmd'/'颜色星等图' 匹配 CMD 图，"
                "'mag_dist'/'星等分布图'/'直方图' 匹配分布图，"
                "'skymap'/'天区图' 匹配天体测量图，"
                "'overlay'/'叠加图'/'检测图' 匹配源检测叠加图，"
                "'all'/'全部' 打开所有图片，或直接传入文件名的一部分。"
                "当用户说'打开图片'、'查看结果'、'显示图表'时调用此工具。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {
                        "type": "string",
                        "description": (
                            "匹配关键词（大小写不敏感）。"
                            "留空或传 'all' 打开全部；"
                            "传 'cmd' 打开颜色-星等图；"
                            "传 'mag_dist' 打开星等分布图；"
                            "传 'skymap' 打开天区分布图；"
                            "传 'overlay' 打开源检测叠加图；"
                            "传文件名片段精确匹配。"
                        )
                    },
                },
                "required": []
            }
        }
    },
]

# 技能函数映射
SKILL_MAP = {
    "download_hst_data":           download_hst_data,
    "run_photometry":              run_photometry,
    "plot_magnitude_distribution": plot_magnitude_distribution,
    "plot_color_magnitude_diagram":plot_color_magnitude_diagram,
    "compute_astrometry":          compute_astrometry,
    "open_image":                  open_image,
}


# ─────────────────────────────────────────────
# 本体论加载与验证
# ─────────────────────────────────────────────

def load_ontology() -> dict:
    with open(ONTOLOGY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def ontology_validate_and_fix(ontology: dict, tool_name: str, args: dict) -> dict:
    """
    本体验证层：对 run_photometry 的 zp 参数进行二次核查并自动修正。
    """
    if tool_name != "run_photometry":
        return args

    filter_name = args.get("filter_name", "")
    given_zp    = args.get("zp", None)

    for inst_name, filters in ontology["Instruments"].items():
        if filter_name in filters:
            expected_zp = filters[filter_name]["zeropoint"]
            if given_zp is None or abs(given_zp - expected_zp) > 0.05:
                print(f"  ⚠️  [本体验证] ZP 不符：LLM 给出 {given_zp}，"
                      f"本体要求 {expected_zp}（{inst_name}/{filter_name}），已自动修正。")
                args["zp"] = expected_zp
            return args

    print(f"  ⚠️  [本体验证] 在本体中未找到 {filter_name} 的 ZP，请检查滤镜名称是否正确。")
    return args


# ─────────────────────────────────────────────
# OpenClaw Agent 主循环
# ─────────────────────────────────────────────

def build_system_prompt(ontology: dict) -> str:
    ontology_str = json.dumps(ontology, ensure_ascii=False, indent=2)
    return f"""你是一个专业的 HST 天文数据处理自主智能体（OpenClaw Agent）。

## 本体规范（严格遵守）
{ontology_str}

## 核心原则：按需调用，不做多余操作

**只调用用户明确要求的步骤**。若某个中间结果已存在（如 FITS 文件、CSV 星表），
直接跳过生成它的步骤，不要重复执行。

### 技能依赖关系（前置条件，不是必须全部执行的流程）

| 技能 | 前置条件 |
|------|---------|
| `run_photometry` | 对应 FITS 文件已存在（若不存在才调用 `download_hst_data`） |
| `compute_astrometry` | CSV 星表已存在（若不存在才先测光） |
| `plot_magnitude_distribution` | CSV 星表已存在 |
| `plot_color_magnitude_diagram` | 两个波段的 CSV 星表均已存在 |
| `open_image` | PNG 文件已存在 |

**判断逻辑**：用户说"画 CMD"时，检查 CSV 是否已有 → 若有则直接绘图，若无则先测光再绘图，
不要无条件从下载开始重跑整个流程。

### 典型调用示例

- 用户：「下载 NGC1850 F814W 数据」→ 只调 `download_hst_data`
- 用户：「对 F814W 测光」→ 只调 `run_photometry`（FITS 已有时）
- 用户：「画星等分布图」→ 只调 `plot_magnitude_distribution`（CSV 已有时）
- 用户：「标注 RA/Dec」→ 只调 `compute_astrometry`
- 用户：「画颜色-星等图」→ 只调 `plot_color_magnitude_diagram`（两波段 CSV 均已有时）
- 用户：「打开图片」→ 只调 `open_image`
- 用户：「完整流程从下载到 CMD」→ 按依赖顺序依次调用所有必要步骤

### ZP 零点（执行 run_photometry 时必须遵守）

zp 值必须从本体的 Instruments 字段中查找，不可猜测。
例：WFC3_IR/F160W → 24.67；WFC3_UVIS/F438W → 25.00；WFC3_UVIS/F814W → 24.70。

### 仪器选择

- 波长 < 1000 nm → WFC3_UVIS 或 ACS_WFC
- 波长 900–1700 nm（近红外，如 F160W）→ 必须用 WFC3_IR

### CMD 推荐滤镜组合（供参考，不强制）

- WFC3_UVIS：F438W + F814W，F555W + F814W
- WFC3_IR：F125W + F160W，F110W + F160W
- ACS_WFC：F606W + F814W，F435W + F814W

### 其他规则

- 每次工具调用后等待结果再决定是否还需要下一步。
- 完成后用中文简洁总结（含文件路径）。若用户只做了单个步骤，不要主动建议继续完整流程。
"""


def _workspace_status() -> str:
    """
    扫描 workspace 目录，生成当前已有文件的简短清单，注入 system prompt。
    让 LLM 知道哪些中间产物（FITS/CSV/PNG）已经存在，避免重复执行已完成的步骤。
    """
    import glob
    from tools import WORKSPACE
    lines = []
    for pattern, label in [("*.fits", "FITS"), ("*_catalog.csv", "CSV星表"),
                            ("*.png", "PNG图像")]:
        files = sorted(os.path.basename(p)
                       for p in glob.glob(os.path.join(WORKSPACE, pattern)))
        if files:
            lines.append(f"  [{label}] " + "、".join(files))
    if not lines:
        return "  （workspace 为空，尚无任何已有文件）"
    return "\n".join(lines)


def run_agent_task(user_prompt: str, ontology: dict,
                   history: list | None = None) -> list:
    """
    执行一次 Agent 任务。
    history: 历史消息列表（支持多轮对话），首次传 None。
    返回更新后的 history。
    """
    messages = history or []
    messages.append({"role": "user", "content": user_prompt})

    print("\n🤖  [OpenClaw Agent] 开始处理任务...\n")

    MAX_STEPS = 15
    for step in range(MAX_STEPS):
        # 每轮重新扫描 workspace，让模型看到最新的中间产物状态
        ws_status = _workspace_status()
        system_content = (build_system_prompt(ontology)
                          + f"\n\n## 当前 workspace 已有文件\n{ws_status}\n"
                          + "根据上表判断哪些步骤可以跳过，不要重复执行已完成的步骤。")
        # ── 调用大模型 ──
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "system", "content": system_content}] + messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.05,
                max_tokens=2048,
            )
        except Exception as e:
            print(f"❌  [错误] 调用模型失败：{e}")
            return messages

        msg = response.choices[0].message

        # 将 assistant 回复序列化后加入历史
        msg_dict: dict = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            msg_dict["tool_calls"] = [
                {
                    "id":   tc.id,
                    "type": "function",
                    "function": {
                        "name":      tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }
                for tc in msg.tool_calls
            ]
        messages.append(msg_dict)

        # ── 无工具调用 → 最终回复 ──
        if not msg.tool_calls:
            if msg.content:
                print(f"\n✅  [Agent 完成]\n{msg.content}\n")
            break

        # ── 执行工具调用 ──
        for tc in msg.tool_calls:
            func_name = tc.function.name
            try:
                func_args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                func_args = {}

            # 本体验证 + 自动修正
            func_args = ontology_validate_and_fix(ontology, func_name, func_args)

            args_display = json.dumps(func_args, ensure_ascii=False)
            print(f"🔧  [技能调用]  {func_name}({args_display})")

            if func_name in SKILL_MAP:
                try:
                    result = SKILL_MAP[func_name](**func_args)
                except TypeError as e:
                    import traceback
                    traceback.print_exc()
                    result = f"参数错误：{e}"
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    result = f"执行出错：{type(e).__name__}: {e}"
            else:
                result = f"未知工具：{func_name}"

            print(f"   ↳  {result}")

            messages.append({
                "role":         "tool",
                "tool_call_id": tc.id,
                "content":      str(result),
            })

    return messages


# ─────────────────────────────────────────────
# 入口：交互式 CLI
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  OpenClaw × HST 天文图像处理流水线 Agent")
    print("  模型：", MODEL_NAME, "  (via Ollama)")
    print("  输入 'exit' 或 'quit' 退出，'clear' 清空对话历史")
    print("=" * 60)

    ontology = load_ontology()
    history: list = []

    # 示例提示
    print("\n💡 示例指令：")
    print("  • 对 NGC1850 的 F814W 波段做完整测光并计算天体测量参数")
    print("  • 对 NGC1850 进行 F438W 和 F814W 双波段测光，计算 RA/Dec 后生成颜色-星等图")
    print("  • 帮我下载 NGC1850 的 ACS_WFC/F606W 数据并测光，标注赤经赤纬")
    print("  • 打开天区分布图       ← 打开 _skymap.png")
    print("  • 查看源检测叠加图     ← 打开 _overlay.png")
    print("  • 打开 CMD 图          ← 打开颜色-星等图")
    print("  • 查看所有图片         ← 打开 workspace 里的全部 PNG\n")

    while True:
        try:
            user_input = input("🧑‍🔬 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print("再见！")
            break
        if user_input.lower() == "clear":
            history = []
            print("✅ 对话历史已清空。")
            continue

        history = run_agent_task(user_input, ontology, history)


if __name__ == "__main__":
    main()
