# 会话磁带 · Cassette Learning

[English](README_EN.md)

**学语言最难的不是背单词，是开口。** 传统产品管考试、管刷题，学了还是张不开嘴。会话磁带解决的是在一个没压力的场景里，慢慢练着开口、把话讲清楚——把对话装进「磁带」，用「复读机」播放和练习。

界面是拟物风格的磁带机和磁带柜：每一盘磁带是一段对话，四个抽屉各是一种练习方式。

| 主页面 · 磁带机 / 复读机 | 我的磁带柜 · 四盘抽屉 |
|:---:|:---:|
| <img src="docs/screenshots/main-player.png" width="260" alt="主页面：磁带机与复读机"> | <img src="docs/screenshots/cassette-library.png" width="260" alt="磁带柜：四盘抽屉"> |

前端实机截图。左：一盘磁带的主页面，含播放 / 出仓 / 说话；右：磁带柜，按闲聊 / 练表达 / 素材等抽屉收纳。

## 四种练习

| 抽屉 | 干什么 |
|---|---|
| 闲聊盘 | 跟 AI 自由聊；她有独立人格与长期记忆 |
| 练表达盘 | 就一个真实话题连续讲一段，按「讲清楚」逐维给提升点 |
| 场景演绎 | 进一个具体场景（咖啡店 / 餐厅 / 机场）做角色扮演 |
| 素材盘 | 粘贴文字 / 贴链接 / 传文件，把正在看的东西变成能聊的一盘带 |

## 项目状态（先说清）

这是从主产品切出开源的**未完成快照**，不是完整产品。已验证与未完结项见下方，细节在 [`STATUS.md`](STATUS.md)。

> 这个包是从主产品仓库**按「用户会不会碰到」精简出来的副本**，用于开源。
> 只留了四盘 + 复读机/磁带这条使用链路；AI 后台自治行为、另一套部署形态、
> 一次性探针全都没带进来。清单见 [`docs/EXTRACTION.md`](docs/EXTRACTION.md)，
> 验收实测见 [`docs/ACCEPTANCE.md`](docs/ACCEPTANCE.md)。

**已验证**（详见 [`docs/ACCEPTANCE.md`](docs/ACCEPTANCE.md)）
- E0 静态：无悬空 import、前端 JS 语法、密钥扫描 0 命中、无凭据文件。
- E1 单测：后端 `agent` 536 例 + `test_runner` 431 例全绿（14 个继承来的红测已逐条审计处理）。
- E2 服务：零 key 起全套，**四盘建盘 / 素材库 / 词块本 / 会话** 全部 200。
- E3 浏览器：四盘 + 素材导入（文本→分析→成盘）点击走通，0 前端报错。

**还没做完 / 未验证**（这是半成品，不是 bug 全清）
1. **真机语音对话未验证**：语音代理没配 key 是纯文本模式；ASR 链路探通过，但**回复生成因账号欠费 / key 失效没跑通**（环境 / 额度问题，不是代码缺陷）。有可用 key 后按 `docs/ACCEPTANCE.md` §7 复跑即可补完。
2. **素材带的 AI 分析依赖 key**：离线时 `hooks / top_chunks / summary` 是空（盘照常建，只是没分析内容）。
3. **两处已知小瑕疵未修**（记在验收档，非阻塞）：场景盘标签误显「闲聊盘」；无 key 下素材带分析为空。

---

## 快速开始（**不需要任何账号或 key**）

三件套，各开一个终端，都从 `opensource/` 下起：

```bash
# 1) 后端 :8002 —— 纯 SQLite，零外部服务
cd backend/app
py -3.12 -m venv .venv
.venv\Scripts\activate             # Windows；Linux/macOS: . .venv/bin/activate
pip install -r ../../requirements.txt
cp ../../.env.example .env
py -3.12 -m uvicorn main:app --host 127.0.0.1 --port 8002

# 2) 语音代理 :3211 —— 没配 key 也能起（纯文本模式）
cd voice
npm install
cp ../.env.example .env           # 两个语音 key 留空即可
node doubao-session-server.mjs

# 3) 前端 :8080
cd frontend
py -3.12 -m http.server 8080 --bind 127.0.0.1
# 打开 http://127.0.0.1:8080/cassette-learning-interaction-review.html
```

**没配语音 key 时**：代理进入「纯文本模式」，`/api/*` 透传照常工作 ——
登录、四盘建盘、素材导入/成盘、词块本、会话全部可用；只有 ASR/TTS/点词发音
不可用。配好 `.env` 里的 `DASHSCOPE_API_KEY`（或 `DOUBAO_VOICE_API_KEY`）重启
即恢复语音。**前端是连 3211 的，不是直连 8002** —— 所以这一层必须起。

> ⚠️ 本机若裸 `python` 是 3.14 且缺依赖，一律用 `py -3.12`，否则会得到假红。

**配模型 key**：回复链路需要 `TUTOR_RESPONSE_BASE_URL` / `TUTOR_RESPONSE_API_KEY` /
`TUTOR_RESPONSE_MODEL`（任意 OpenAI 兼容端点）。不配也能建盘、导入素材、跑通
整条 HTTP 链路，只是 AI 回复会走兜底并重试约 1 分钟 —— 这是缺 key 的表现，
不是故障。`.env.example` 里列了所有需要填的项，全是空占位。

`WX_DEV_MODE=1` 是**必需项**：开源包没有微信小程序 AppID/Secret，不开这个开关
`/auth/wx_login` 会 500。生产环境请换成真实登录并关掉。

前端 `cassette-learning-interaction-review.html` 是唯一母版；改完要重跑
`py -3.12 build_web.py`（生成 `web-dist/index.html`），`--check` 只校验 8 处锚点。

---

## 目录

```
opensource/
├── README.md  LICENSE  .gitignore  .env.example  requirements.txt
├── frontend/
│   ├── cassette-learning-interaction-review.html   # 母版（唯一真源，零外部资源）
│   ├── build_web.py                                # 母版 → web-dist
│   └── web-dist/index.html                         # 构建产物
├── backend/
│   ├── app/                 # main.py + 逐轮内核 + engine/memory/rag/auth
│   │   ├── agent/           # 四盘共用内核 tutor_agent.py、盘型规则、单测
│   │   ├── engine/          # 表达式五维、素材解析/归纳、词块、话题库、文件解析
│   │   ├── memory/          # L1/L2/L3（只有本地 SQLite + JSON 一种后端）
│   │   ├── rag|skill|loop|auth|test_runner/
│   │   └── ...
│   └── knowledge_base/chunks/  # RAG 播种语料（52 个知识点）
├── voice/                  # ASR/TTS + /api 透传（3 个 .mjs + package.json）
├── tools/                  # 验收脚本（route_dump / check_frontend_js）
└── docs/                   # EXTRACTION.md / ACCEPTANCE.md
```

**没有** `db/` —— SQLite 后端自己建 39 张表（见 `memory/l2_sqlite.py`），不需要
SQL 迁移脚本。也**没有** Postgres / Redis 后端。

---

## 跑测试

后端单测用 **unittest**（不是 pytest）：

```bash
cd backend/app
MEMORY_BACKEND=local CONVERSATION_DIRECTOR_API_KEY=sk-offline-test-dummy \
  py -3.12 -m unittest discover -s agent -p "test_*.py"

MEMORY_BACKEND=local WX_DEV_MODE=1 CONVERSATION_DIRECTOR_API_KEY=sk-offline-test-dummy \
  py -3.12 -m unittest discover -s test_runner -p "test_*.py"
```

占位 key 是让导演模块不退化（测试用假 client，不联网）。
两套测试**目前全绿**（`agent` 536 例、`test_runner` 431 例）。拆包时带过来的
14 个红测已逐条审计：13 个是测试自己缺前置（总开关没开 / 没绕开系统代理），
改测试修好；1 个断言的是已被产品决策废弃的旧规则，删掉。逐条理由见
`docs/ACCEPTANCE.md` §1。
前端：`py -3.12 tools/check_frontend_js.py`（3 个 script 块 `node --check`）。

> 如果你开着 HTTP 代理跑测试：素材盘的抓取用例会在 `setUpClass` 里自己把
> `127.0.0.1` 加进 `NO_PROXY`，不需要你手动处理。

---

## 隐私 / 脱敏

- 母版里原来写死了开发者的真实设备 UUID（= 真账号 user_id，能直接登录读数据）。
  本包改成**首次运行生成随机 UUID 存 localStorage**，功能不变、源码里不再有任何人身份。
- 「回到初始」原来对真账号做硬拦截，本包去掉该保护（每人只删自己的数据，
  后端仍校验 owner）。
- 全包扫过 `ark-` / `sk-` / 明文 key / 真账号 UUID / 作者绝对路径 / 局域网 IP：
  **0 命中**。语音与模型 key 全部走环境变量，`.env` 在 `.gitignore` 里，
  仓库里只有空值占位的 `.env.example`。
- 前端把音频 base64 存在 localStorage（`cassette-state-v2`）—— 产品既有行为，
  既有配额风险也有「语音数据落本地」的隐私含义，继续开发时请留意。

---

## 许可证
> **语料版权**：`backend/knowledge_base/chunks/` 下 52 个 KN 文件为团队原创的外语教学法教学笔记（非抓取第三方原文），与代码采用同一许可证。


MIT（见 [LICENSE](LICENSE)）—— © 2026 WCGG147。`voice/` 里各家语音协议的适配层、
`knowledge_base/chunks/` 语料均为原创内容，与代码同协议开源。

---

由 lingbin（一间工作室）开发。另一个项目 [Alice](https://github.com/wcgg147/alice-life-digital-persona-) 是长期陪伴型数字个体的实验。
