/* 龟龟TTS 前端（原生 JS，无需联网） */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const store = {
  get(k, d) { try { const v = localStorage.getItem("gg_" + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("gg_" + k, JSON.stringify(v)); } catch {} },
};

async function api(path, opts = {}) {
  const o = { ...opts };
  if (o.json !== undefined) {
    o.method = o.method || "POST";
    o.headers = { "Content-Type": "application/json" };
    o.body = JSON.stringify(o.json);
    delete o.json;
  }
  let r;
  try { r = await fetch(path, o); } catch (e) { throw new Error("连不上本地服务，程序可能已经退出，请重新打开龟龟TTS"); }
  let data = null;
  try { data = await r.json(); } catch {}
  if (r.status === 404 && path.startsWith("/api/")) {
    // 这个接口后端还不认识，几乎一定是程序还开着旧版本（页面是新的、程序是旧的）
    throw new Error("这个功能需要重启龟龟TTS 才能用：在页面最底下点「退出」，再双击桌面上的「龟龟TTS」重新打开");
  }
  if (!r.ok) throw new Error((data && (data.detail || data.error)) || "请求失败（" + r.status + "）");
  return data;
}

function toast(msg, err = false) {
  const d = document.createElement("div");
  d.textContent = msg;
  if (err) d.className = "err";
  $("#toast").appendChild(d);
  setTimeout(() => d.remove(), err ? 7000 : 3500);
}

const engName = (e) => !e ? "" : e === "声音合成" ? e : /^GPT/.test(e) ? "配音" : /^Index/.test(e) ? "配音（带情绪）" : /^Seed/.test(e) ? "真人变声" : e;
const fmtDur = (s) => { s = Math.round(s || 0); return s >= 60 ? Math.floor(s / 60) + " 分 " + (s % 60) + " 秒" : s + " 秒"; };

/* ---------------- 通用小部件 ---------------- */
const FMTS = {};
// 真人感和房间感的自动档位（2026-11-18）。
//
// 为什么不给用户开关：这两样是"听着像真人"的**必要条件**，
// 不是风格偏好。真人录音的静音处是 −58 dB 的房间本底，
// 不是数字零；真人说话会在停顿时吸气。
// 做成滑块就等于给了用户一个"把效果拉坏"的按钮，而且没有多少人知道该往哪拉。
//
// 值是按参考音频「毒舌大壮.mp3」标定的：
//   底噪  −60 dB（参考音频实测 −58 dB）
//   气口  停顿里插，概率 30%（标 {{气}} 的地方 85%）
//   混响  极轻（−26 dB 湿声），重了就是"在厕所里说话"
const AUTO_HUMAN = 0.6;
const AUTO_ROOM = 0.35;

function slider(id, label, min, max, step, val, fmt = (v) => v, help = "") {
  FMTS[id] = fmt;
  return `<div class="slider"><div class="top"><b>${label}${help ? ` <span class="hint">${help}</span>` : ""}</b><output id="${id}_o">${fmt(val)}</output></div>
  <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}" data-fmt="1"></div>`;
}
function bindSliders(root, fmts = {}) {
  $$('input[type=range][data-fmt]', root).forEach((el) => {
    const f = fmts[el.id] || FMTS[el.id] || ((v) => v);
    const upd = () => { const o = $("#" + el.id + "_o", root); if (o) o.textContent = f(+el.value); };
    el.addEventListener("input", upd); upd();
  });
}
const val = (id) => { const el = document.getElementById(id); return el.type === "checkbox" ? el.checked : el.type === "range" || el.type === "number" ? +el.value : el.value; };

function consoleBar(id, btnLabel) {
  return `<div class="console" id="${id}"><div class="vu">${"<i></i>".repeat(12)}</div>
    <div class="msg"><b>准备就绪</b><span>选好声音、写好文字就可以开始</span></div>
    <button id="${id}_pv" class="pv-btn" title="先做一小段听听，不用等整篇">试听</button>
    <button class="primary big" id="${id}_go">${btnLabel}</button></div>`;
}
function setConsole(id, busy, title, text) {
  const el = document.getElementById(id);
  if (!el) return;
  el.classList.toggle("busy", !!busy);
  $(".msg", el).innerHTML = `<b>${esc(title)}</b><span>${esc(text || "")}</span>`;
  $("#" + id + "_go").disabled = !!busy;
}

/* 轮询一个任务直到结束 */
function trackJob(jobId, onUpdate) {
  return new Promise((resolve, reject) => {
    const tick = async () => {
      let j;
      try { j = await api("/api/jobs/" + jobId); } catch (e) { reject(e); return; }
      onUpdate && onUpdate(j);
      if (j.status === "done") resolve(j.result);
      else if (j.status === "error" || j.status === "cancelled") reject(new Error(j.error || "任务失败"));
      else setTimeout(tick, 1000);
    };
    tick();
  });
}

async function runJob(consoleId, startFn, onDone, previewFn) {
  setConsole(consoleId, true, "已提交", "排队中…");
  try {
    const { job } = await startFn();
    // 边做边听：做够一段就把试听按钮变成“听前 N 段”，点了直接放
    let heardReady = 0;
    const pv = document.getElementById(consoleId + "_pv");
    if (pv && previewFn) {
      pv.classList.add("live");
      pv.textContent = "试听";
      pv.onclick = async () => {
        try {
          const r = await api("/api/jobs/" + job + "/ready");
          if (!r || !r.url) { toast("还在准备，再等一会儿"); return; }
          previewFn({ url: r.url, preview: true, text: "（已经做好的前 " + r.ready + " 段）", dur: r.dur });
        } catch (e) { toast(e.message, true); }
      };
    }
    const res = await trackJob(job, (j) => {
      const t = j.status === "queued" ? "排队中" : "进行中";
      setConsole(consoleId, true, t, j.msg);
      const m = /第 (\d+)\/(\d+) 段/.exec(j.msg || "");
      if (m && pv && +m[1] > heardReady) {
        heardReady = +m[1] - 1;
        if (heardReady > 0) pv.textContent = "听前 " + Math.min(heardReady, 3) + " 段";
      }
    });
    setConsole(consoleId, false, "完成", res && res.dur ? "时长 " + fmtDur(res.dur) : "");
    onDone && onDone(res);
  } catch (e) {
    setConsole(consoleId, false, "没有成功", e.message);
    toast(e.message, true);
  }
}

/* 试听播放条：一开始是隐藏的，点「试听」有结果后才出现 */
function previewBox(consoleId) {
  return `<div class="pvbox" id="${consoleId}_box" hidden>
    <div class="pvhead"><b>试听</b><span id="${consoleId}_note" class="hint"></span><span class="grow"></span>
      <button type="button" class="small ghost" id="${consoleId}_close">收起</button></div>
    <audio controls preload="auto" id="${consoleId}_audio"></audio></div>`;
}

/* 把试听结果显示出来并自动播放一次 */
function showPreview(consoleId, r) {
  const box = document.getElementById(consoleId + "_box");
  if (!box || !r || !r.url) return;
  box.hidden = false;
  const au = document.getElementById(consoleId + "_audio");
  const note = document.getElementById(consoleId + "_note");
  note.textContent = [r.text ? "“" + String(r.text).slice(0, 26) + (String(r.text).length > 26 ? "…" : "") + "”" : "",
    r.dur ? fmtDur(r.dur) : "", r.preview ? "" : ""].filter(Boolean).join(" · ");
  au.src = r.url;
  au.currentTime = 0;
  au.play().catch(() => {});
  const close = document.getElementById(consoleId + "_close");
  if (close) close.onclick = () => { box.hidden = true; };
}

/* 「试听」按钮：先合一小段马上听。每次点都按当前参数重新合成一份。 */
function bindPreview(consoleId, buildFn, showFn) {
  const btn = document.getElementById(consoleId + "_pv");
  if (!btn) return;
  btn.classList.remove("live");
  btn.textContent = "试听";
  btn.onclick = async () => {
    let req;
    try { req = buildFn(); } catch (e) { if (e) toast(e.message, true); return; }
    if (!req) return;
    btn.disabled = true;
    btn.textContent = "正在做试听…";
    try {
      setConsole(consoleId, true, "正在做试听", "只做开头一小段，几秒钟就好");
      const { job } = await req();
      const res = await trackJob(job, (j) => {
        setConsole(consoleId, true, "正在做试听", j.msg);
      });
      setConsole(consoleId, false, "试听做好了", "听完满意再点右边生成整篇");
      showFn(res);
    } catch (e) {
      setConsole(consoleId, false, "准备就绪", "选好声音、写好文字就可以开始");
      toast(e.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "重新生成试听";
    }
  };
}

/* 插入停顿 + 一键收拾文案。
   这一条以前有 11 个控件（9 个预设毫秒 + 自定义 + 每句都加 + 加标点 + 标表演
   + 清除表演 + 清除停顿），一排按钮横着铺开，看着就是一堵墙。
   现在收成 4 个：一个时长下拉、一个插入、一个「收拾文案」下拉、一个撤销。
   时长下拉里已经带了「每句都加」这个最常用的批量动作。 */
function pauseBar(id, opts) {
  // slim：只留「收拾文案」。变声页的文案就一两句，插入停顿用不着，
  // 摆在那儿只会让人以为要逐个调时长。
  const slim = opts && opts.slim;
  const hist = store.get("pause_hist", []);
  const times = [...new Set([...hist, 200, 500, 1000, 2000, 4000])].sort((a, b) => a - b);
  // 默认停在 500 毫秒——比"随手一个逗号的停顿"长一点，比一秒短，
  // 是解说里最常见的句间停顿。排序后第一个可能是 200，太短了。
  const def = times.includes(500) ? 500 : times[Math.min(2, times.length - 1)];
  // 这一条以前有 11 个控件（9 个预设毫秒 + 自定义 + 每句都加 + 加标点 + 标表演
  // + 清除表演 + 清除停顿），一排按钮横着铺开，看着就是一堵墙。
  // 现在收成 4 个：一个主按钮「收拾文案」，一组「停顿」控件，一个「更多」下拉。
  // 主按钮放在最左边，因为它是这一页唯一真正要按的按钮。
  return `<div class="pausebar" data-for="${id}">
    <button type="button" class="pb-main" data-polish title="让程序按语气断句，并标出哪里该重、哪里该换气、哪里该换语气">收拾文案</button>
    ${slim ? "" : `<span class="pb-sep"></span>
    <select class="pb-time" aria-label="停顿时长">
      ${times.map((x) => `<option value="${x}" ${x === def ? "selected" : ""}>${x >= 1000 ? (x / 1000) + " 秒" : x + " 毫秒"}</option>`).join("")}
    </select>
    <button type="button" data-insert title="在光标处插入一段停顿">插入停顿</button>
    <select class="pb-acts" aria-label="更多操作">
      <option value="">更多…</option>
      <option value="each">每句都加停顿</option>
      <option value="punc">只断句（加标点）</option>
      <option value="direct">只标表演（重音·换气·语气）</option>
      <option value="unmark">清除表演记号</option>
      <option value="unpause">清除所有停顿</option>
    </select>`}
    <span class="pb-status"></span>
  </div>
  <p class="hint pb-tip">换行只用来排版，不会断句——一行说完、话没说完，配音会自然地连下去。
    点「收拾文案」让程序按语气断句、标出哪里该重、哪里该换气，
    这是"像在说话"和"在念稿"的分界线；也可以直接打 #!4000ms# 表示停 4 秒。</p>`;
}

/* 给文案的每一句后面都插一个停顿标记（最后一句不加，免得结尾留一段静音）。
   已有的标记先清掉，避免重复叠加。分句按换行和句末标点算，
   连续的标点（比如"？！"）不会拆成两句。 */
function pauseEverySentence(text, ms) {
  const tag = "#!" + Math.round(ms) + "ms#";
  const clean = text.replace(PAUSE_RE, "");
  const keep = "\n。！？!?…～~";
  const parts = [];
  let buf = "";
  for (const ch of clean) {
    buf += ch;
    if (keep.includes(ch)) {
      if (buf.replace(/[\s\n。！？!?…～~]/g, "") === "" && parts.length) {
        parts[parts.length - 1] += buf;  // 只有标点，并进上一句
      } else {
        parts.push(buf);
      }
      buf = "";
    }
  }
  if (buf) parts.push(buf);
  const out = [];
  const tailText = [];  // 末尾的空行/空白保留在最后
  for (let i = 0; i < parts.length; i++) {
    const s = parts[i];
    if (!s.trim()) { tailText.push(s); continue; }
    const blank = (s.match(/\s+$/) || [""])[0];
    const body = s.slice(0, s.length - blank.length);
    if (i === parts.length - 1) out.push(body + blank);  // 最后一句不加停顿
    else out.push(body + tag + blank);
  }
  return out.join("") + tailText.join("");
}

function bindPauseBar(root) {
  $$(".pausebar", root).forEach((bar) => {
    const ta = document.getElementById(bar.dataset.for);
    const fire = () => ta.dispatchEvent(new Event("input"));
    // slim 模式下有些控件不存在（.pb-time 等），取之前先确认在
    const timeSel = $(".pb-time", bar);
    const ms = () => (timeSel ? +timeSel.value : 500);
    const ins = () => {
      const n = ms();
      const tag = "#!" + n + "ms#";  // 一律写毫秒，4 秒就是 #!4000ms#，统一好认
      const st = ta.selectionStart ?? ta.value.length, en = ta.selectionEnd ?? st;
      ta.value = ta.value.slice(0, st) + tag + ta.value.slice(en);
      ta.focus(); ta.selectionStart = ta.selectionEnd = st + tag.length;
      fire();
    };
    const remember = (n) => {
      const h = [n, ...store.get("pause_hist", []).filter((x) => x !== n)].slice(0, 6);
      store.set("pause_hist", h);
    };
    // mousedown 上 preventDefault：不让按钮抢焦点，
    // 否则点一下按钮，文案框里的光标位置就丢了，停顿插不到想去的地方
    const insBtn = $("[data-insert]", bar);
    if (insBtn) {
      insBtn.onmousedown = (e) => e.preventDefault();
      insBtn.onclick = () => { ins(); remember(ms()); };
    }

    // 「收拾文案」：断句 + 标表演合成一个动作。
    // 这两件事有先后顺序（先断句，标表演才知道哪句该重、哪句前该换气），
    // 用户不该管这个顺序，所以合成一个按钮。
    const polish = $("[data-polish]", bar);
    polish.onmousedown = (e) => e.preventDefault();
    polish.onclick = async () => {
      if (!ta.value.trim()) { toast("请先写文案", true); return; }
      const keep = ta.value;
      polish.disabled = true;
      const old = polish.textContent;
      try {
        const { job } = await api("/api/polish", { json: { text: keep, punc: true, direct: true } });
        const r = await trackJob(job, (j) => {
          const mm = /(\d+)\/(\d+)/.exec(j.msg || "");
          status.textContent = mm ? `收拾中 ${mm[1]}/${mm[2]}` : "收拾中…";
        });
        if (r.text) {
          ta.value = r.text;
          ta.focus();
          fire();
          const mk = r.marks || {};
          const done = [];
          if (mk.重音) done.push(mk.重音 + " 处重音");
          if (mk.气口) done.push(mk.气口 + " 处换气");
          if (mk.情绪) done.push(mk.情绪 + " 处换语气");
          (r.notes || []).forEach((nn) => toast(nn, true));
          toast(done.length ? "收拾好了：" + done.join("、") : "收拾好了");
        }
      } catch (e) {
        toast(e.message, true);
      } finally {
        polish.disabled = false;
        polish.textContent = old;
        status.textContent = "";
      }
    };

    // 「更多」下拉：剩下五件事
    const acts = $(".pb-acts", bar);
    const status = $(".pb-status", bar);
    if (!acts) return;
    acts.onchange = async () => {
      const act = acts.value;
      acts.value = "";
      if (!act) return;
      if (!ta.value.trim()) { toast("请先写文案", true); return; }
      const keep = ta.value;
      if (act === "each") {
        ta.value = pauseEverySentence(ta.value, ms());
        ta.focus();
        fire();
        remember(ms());
        toast("每句后面都加了 " + ms() + "ms 停顿");
        return;
      }
      if (act === "unmark") {
        if (!/\{\{[^\}]*\}\}/.test(keep)) { toast("这段里没有表演记号"); return; }
        try {
          const r = await api("/api/direct/clear", { json: { text: keep } });
          ta.value = r.text || keep;
          ta.focus(); fire();
          toast("表演记号清掉了");
        } catch (e) { toast(e.message, true); }
        return;
      }
      if (act === "unpause") {
        const n = (keep.match(PAUSE_RE) || []).length;
        if (!n) { toast("文案里没有停顿标记"); return; }
        ta.value = keep.replace(PAUSE_RE, "");
        ta.focus(); fire();
        toast("已清除 " + n + " 个停顿标记");
        return;
      }
      // 要跑大模型的两件事（只断句 / 只标表演）
      acts.disabled = true;
      try {
        const body = act === "punc" ? { text: keep, punc: true, direct: false }
          : { text: keep, punc: false, direct: true };
        const { job } = await api("/api/polish", { json: body });
        const r = await trackJob(job, (j) => {
          const mm = /(\d+)\/(\d+)/.exec(j.msg || "");
          status.textContent = mm ? `正在收拾 ${mm[1]}/${mm[2]}` : "正在收拾…";
        });
        if (r.text) {
          ta.value = r.text;
          ta.focus();
          fire();
          const mk = r.marks || {};
          const done = [];
          if (mk.重音) done.push(mk.重音 + " 处重音");
          if (mk.气口) done.push(mk.气口 + " 处换气");
          if (mk.情绪) done.push(mk.情绪 + " 处换语气");
          (r.notes || []).forEach((nn) => toast(nn, true));
          toast(done.length ? "收拾好了：" + done.join("、") : "收拾好了");
        }
      } catch (e) {
        toast(e.message, true);
      } finally {
        acts.disabled = false;
        status.textContent = "";
      }
    };
  });
}
const PAUSE_RE = /#[!！]\s*\d+(?:\.\d+)?\s*(?:ms|毫秒|s|秒)?\s*#|[\[【<＜]\s*停顿?\s*\d+(?:\.\d+)?\s*(?:ms|毫秒|s|秒)?\s*[\]】>＞]/gi;
const countText = (t) => t.replace(PAUSE_RE, "").replace(/\s/g, "").length;

/* 稿子标点多不多。标点很少的时候引擎切不开句、也没有换气的地方，
   语气和停顿会一平到底——这时候提醒用户点“加标点”让大模型按语气断一下。
   注意不是逼着每句都加：一段话一个标点都没有才算“没有标点”。 */
function isPunctuated(text) {
  const body = (text || "").replace(PAUSE_RE, "");
  const n = body.replace(/[^\w一-鿿]/g, "").length;
  const p = (body.match(/[，。！？!?…、；：,.;:]/g) || []).length;
  return p > 0 && p * 40 >= Math.max(n, 1);
}

/* 把文字按字数预算截短，尽量停在标点上（参考文字对不上音频时用） */
function cutToBudget(text, budget) {
  const clean = text.replace(PAUSE_RE, "");
  let out = "", n = 0;
  for (const ch of clean) {
    if (n >= budget) break;
    out += ch;
    if (/[\w一-鿿]/.test(ch)) n++;
  }
  for (let i = out.length - 1; i > Math.floor(out.length / 2); i--) {
    if ("，。！？、,.!?;；：".includes(out[i])) return out.slice(0, i + 1);
  }
  return out;
}

/* 声音下拉框 */
let VOICES = [];
async function loadVoices() { VOICES = await api("/api/voices"); return VOICES; }
function voiceOptions(sel) {
  if (!VOICES.length) return `<option value="">（声音库是空的，请先添加声音）</option>`;
  return VOICES.map((v) => `<option value="${v.id}" ${v.id === sel ? "selected" : ""}>${esc(v.name)}${v.trained ? "（专属模型）" : ""}</option>`).join("");
}

/* 结果卡片 */
function takeHTML(r, isNew) {
  return `<div class="take ${isNew ? "new" : ""}">
    <div class="t">${esc(r.text || r.name)}</div>
    <audio controls preload="metadata" src="${r.url}"></audio>
    <div class="m"><span>${[engName(r.engine), r.voice, fmtDur(r.dur)].filter(Boolean).map(esc).join("，")}</span>
      <span><a href="${r.url.split("?")[0]}" download="${esc(r.name)}"><button class="small ghost">下载</button></a>
      <button class="small ghost" data-open="${esc(r.file)}">打开位置</button>
      <button class="small ghost danger" data-deltake="${esc(r.file)}">删除</button></span></div></div>`;
}
document.addEventListener("click", async (e) => {
  const d = e.target.closest("[data-deltake]");
  if (d) {
    if (!confirm("删除这段音频？")) return;
    try {
      await api("/api/outputs?file=" + encodeURIComponent(d.dataset.deltake), { method: "DELETE" });
      for (const k in SESSION) SESSION[k] = SESSION[k].filter((r) => r.file !== d.dataset.deltake);
      d.closest(".take").remove();
    } catch (x) { toast(x.message, true); }
    return;
  }
  const b = e.target.closest("[data-open]");
  if (b) api("/api/open", { json: { file: b.dataset.open } }).catch((x) => toast(x.message, true));
});

/* 录音 + 上传 小部件。onReady({path,url,dur}) */
function mountRecorder(el, onReady, opts = {}) {
  el.innerHTML = `<div class="recorder">
    <div class="row"><button class="rec" data-r="rec"><span class="lamp"></span>开始录音</button>
      <span class="hint" data-r="time">${opts.tip || "对着麦克风说话，录完点停止"}</span></div>
    <div class="lvl"><div data-r="lvl"></div></div>
    <div class="drop" data-r="drop" style="margin-top:10px">或者把音频文件拖到这里 / 点击选择文件<br><span class="hint">支持 wav、mp3、m4a、flac、视频文件也行</span></div>
    <input type="file" data-r="file" accept="audio/*,video/*" hidden>
    <div data-r="out" style="margin-top:10px"></div></div>`;
  const rec = $(".recorder", el), btn = $('[data-r=rec]', el), lvl = $('[data-r=lvl]', el), tm = $('[data-r=time]', el);
  const out = $('[data-r=out]', el), drop = $('[data-r=drop]', el), file = $('[data-r=file]', el);
  let mr = null, chunks = [], stream = null, raf = 0, t0 = 0, ac = null;

  async function upload(blob, name) {
    out.innerHTML = `<span class="hint">正在处理音频…</span>`;
    const fd = new FormData();
    fd.append("file", blob, name);
    try {
      const r = await api("/api/upload", { method: "POST", body: fd });
      out.innerHTML = `<audio controls src="${r.url}"></audio><div class="row"><span class="hint grow">已准备好：${esc(name)}，${fmtDur(r.dur)}</span>
        <button class="small ghost danger" data-r="clear">删掉，重新录/选</button></div>`;
      $('[data-r=clear]', out).onclick = () => { out.innerHTML = ""; file.value = ""; onReady(null); };
      onReady(r);
    } catch (e) { out.innerHTML = ""; toast(e.message, true); }
  }
  btn.onclick = async () => {
    if (mr) { mr.stop(); return; }
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } }); }
    catch (e) { toast("打不开麦克风：请点浏览器地址栏左侧的图标，允许使用麦克风，或检查麦克风是否插好", true); return; }
    ac = new AudioContext();
    const an = ac.createAnalyser(); an.fftSize = 1024;
    ac.createMediaStreamSource(stream).connect(an);
    const buf = new Float32Array(an.fftSize);
    const draw = () => {
      an.getFloatTimeDomainData(buf);
      let pk = 0; for (const x of buf) pk = Math.max(pk, Math.abs(x));
      lvl.style.width = Math.min(100, pk * 110) + "%";
      tm.textContent = "录音中 " + ((Date.now() - t0) / 1000).toFixed(1) + " 秒";
      raf = requestAnimationFrame(draw);
    };
    chunks = [];
    mr = new MediaRecorder(stream);
    mr.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    mr.onstop = () => {
      cancelAnimationFrame(raf); lvl.style.width = "0";
      stream.getTracks().forEach((t) => t.stop()); ac.close();
      rec.classList.remove("on"); btn.classList.remove("on");
      btn.innerHTML = `<span class="lamp"></span>重新录音`; tm.textContent = "录好了";
      mr = null;
      upload(new Blob(chunks, { type: "audio/webm" }), "录音.webm");
    };
    t0 = Date.now(); mr.start(); draw();
    rec.classList.add("on"); btn.classList.add("on"); btn.innerHTML = `<span class="lamp"></span>停止录音`;
  };
  drop.onclick = () => file.click();
  file.onchange = () => file.files[0] && upload(file.files[0], file.files[0].name);
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); const f = e.dataTransfer.files[0]; f && upload(f, f.name); };
}

/* ---------------- 页面：声音库 ---------------- */
const pages = {};
let curVoice = store.get("voice", "");

pages.voices = async (m) => {
  await loadVoices();
  if (!VOICES.find((v) => v.id === curVoice)) curVoice = VOICES[0]?.id || "";
  m.innerHTML = `<div class="page-head"><div><h1>声音</h1>
    <p>每个声音需要一段清晰的人声。添加后，挑出其中 3~10 秒只有一个人说话、没有背景音乐的片段，并写上这段说的是什么，配音效果最好。</p></div></div>
    ${pageTabs("voices", [["voices", "声音库"], ["train", "训练专属声音"]])}
    <div class="cols"><div><div class="voices" id="vgrid"></div><div id="vedit"></div></div>
    <div><div class="panel"><h2>添加声音</h2>
      <label class="f"><span>名字</span><input type="text" id="nv_name" placeholder="比如：我自己 / 解说腔"></label>
      <label class="f"><span>备注<em>可不填</em></span><input type="text" id="nv_note" placeholder="比如：录音棚录的，语速偏快"></label>
      <div class="f"><span style="font-weight:600;font-size:13px;display:block;margin-bottom:6px">声音素材</span><div id="nv_rec"></div></div>
      <button class="primary" id="nv_go" disabled>添加到声音库</button>
      <p class="hint">素材越干净越好：最好 10 秒到 1 分钟，只有一个人说话。想要“学习一整段长音频”，请切到“训练专属声音”。</p>
    </div></div></div>`;
  let up = null;
  mountRecorder($("#nv_rec"), (r) => { up = r; $("#nv_go").disabled = !r; });
  $("#nv_go").onclick = async () => {
    if (!up) return;
    const name = $("#nv_name").value.trim() || "未命名声音";
    const blob = await (await fetch(up.url)).blob();
    const fd = new FormData();
    fd.append("name", name); fd.append("note", $("#nv_note").value); fd.append("file", blob, "voice.wav");
    $("#nv_go").disabled = true;
    try {
      const v = await api("/api/voices", { method: "POST", body: fd });
      curVoice = v.id; store.set("voice", v.id);
      toast("已添加：" + v.name + "，请在左边设置参考片段的文字");
      pages.voices(m);
    } catch (e) { toast(e.message, true); $("#nv_go").disabled = false; }
  };
  bindTabs(m, "voices");
  drawVoiceGrid(m);
};

function drawVoiceGrid(m) {
  const g = $("#vgrid");
  if (!VOICES.length) { g.innerHTML = `<div class="empty" style="grid-column:1/-1">还没有声音。在右边上传或录一段，或者切到上面的“训练专属声音”用长音频训练一个。</div>`; $("#vedit").innerHTML = ""; return; }
  g.innerHTML = VOICES.map((v) => `<button class="vcard ${v.id === curVoice ? "on" : ""}" data-v="${v.id}">
    <b>${esc(v.name)}</b><span class="hint">${esc(v.note || v.created || "")}</span>
    <div class="tags">${v.trained ? `<span class="tag gold">专属模型</span>` : `<span class="tag">参考音频 ${fmtDur(v.ref_dur)}</span>`}
    ${v.clip && v.clip.text ? `<span class="tag teal">参考文字已填</span>` : `<span class="tag red">缺参考文字</span>`}</div></button>`).join("");
  $$(".vcard", g).forEach((b) => b.onclick = () => { curVoice = b.dataset.v; store.set("voice", curVoice); drawVoiceGrid(m); });
  drawVoiceEditor(VOICES.find((v) => v.id === curVoice), m);
}

function drawVoiceEditor(v, m) {
  const e = $("#vedit");
  if (!v) { e.innerHTML = ""; return; }
  const c = v.clip || {};
  e.innerHTML = `<div class="panel" style="margin-top:18px"><h2>${esc(v.name)}</h2>
    <div class="grid2"><label class="f"><span>名字</span><input type="text" id="ve_name" value="${esc(v.name)}"></label>
    <label class="f"><span>备注</span><input type="text" id="ve_note" value="${esc(v.note || "")}"></label></div>
    <label class="f"><span>完整参考音频<em>${fmtDur(v.ref_dur)}，带情绪的配音和真人变声用它</em></span><audio id="ve_ref" controls src="${v.ref_url}"></audio></label>
    <div id="ve_qc"></div>
    <h3>配音参考片段（必须 3~10 秒）</h3>
    <div class="row"><label class="f"><span>从第几秒开始</span><input type="number" id="ve_s" step="0.1" min="0" value="${c.start ?? 0}" style="width:120px"></label>
      <label class="f"><span>到第几秒结束</span><input type="number" id="ve_e" step="0.1" min="0" value="${c.end ?? 8}" style="width:120px"></label>
      <button id="ve_play" style="margin-top:8px">试听这一段</button><span class="hint" id="ve_len" style="margin-top:8px"></span></div>
    <label class="f"><span>这一段说的是什么<em>一字不差地写，标点也写上，效果更好</em></span>
      <textarea id="ve_text" style="min-height:70px" placeholder="点“自动识别”让程序听写，再手动改错字">${esc(c.text || "")}</textarea></label>
    <div id="ve_fit"></div>
    <div class="row" style="margin-bottom:14px"><button id="ve_asr">自动识别文字</button><span class="hint" id="ve_asr_s"></span></div>
    ${v.trained ? `<div class="callout teal">这是用长音频训练出来的专属模型，配音时会自动使用它。</div>` :
      `<label class="f"><span>默认用的通用模型</span><select id="ve_base">
        <option value="v2ProPlus" ${v.base !== "v5" ? "selected" : ""}>通用模型 A（稳，适合大多数）</option>
        <option value="v5" ${v.base === "v5" ? "selected" : ""}>通用模型 B（更贴近参考片段的音色）</option></select></label>`}
    <div class="row"><button class="primary" id="ve_save">保存</button>
      <button class="ghost" id="ve_use">用这个声音去配音</button><span class="grow"></span>
      <button class="danger ghost" id="ve_del">删除这个声音</button></div></div>`;
  const ref = $("#ve_ref");
  const updLen = () => { const d = val("ve_e") - val("ve_s"); $("#ve_len").textContent = "长度 " + d.toFixed(1) + " 秒" + (d < 3 || d > 10 ? "（要在 3~10 秒之间）" : ""); };
  $("#ve_s").oninput = $("#ve_e").oninput = updLen; updLen();
  /* 素材体检：把"为什么这个声音听着别扭"直接说出来。
     不体检的话，音量太小 / 底噪偏高 / 录音削顶了这些只能靠猜。
     程序会自动把音量、直流偏置这些收拾好，但削顶和底噪是素材本身的毛病，
     只能靠重录解决——所以要告诉用户。 */
  {
    const box = $("#ve_qc");
    const qc = v.ref_check;
    if (!box) { }
    else if (!qc || !qc.seconds) {
      box.innerHTML = "";
    } else if (qc.ok) {
      box.innerHTML = `<div class="callout teal">素材体检通过：${qc.seconds.toFixed(1)} 秒，音量合适，没有明显底噪。
        程序会自动把音量和底噪收拾好再拿去克隆音色。</div>`;
    } else {
      box.innerHTML = `<div class="callout">素材有 ${qc.issues.length} 处问题，会影响克隆出来的音色：
        <ul style="margin:6px 0 0 18px;padding:0">${qc.issues.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
        音量偏小、直流偏置这类程序能自动收拾；削波和底噪只能换素材或换个安静的地方重录。</div>`;
    }
  }
  /* 参考文字的实时体检：这段音频几秒种，就只装得下那么多字。
     字数明显超了要当场说出来，否则引擎拿错位的文字去学发音，
     出来的声音就会念错字、读错声调（“起”读成“奇”这类）。
     预算用后端算好的 clip_check（含这个声音自己的语速）。 */
  const fitTip = () => {
    const box = $("#ve_fit");
    if (!box) return;
    const d = Math.max(0, val("ve_e") - val("ve_s"));
    const n = val("ve_text").replace(/[^\w一-鿿]/g, "").length;
    const ck = v.clip_check || {};
    const spk = ck.spk_rate || 6;
    const budget = Math.max(1, Math.floor(d * spk));
    const full = n / spk;
    const need = +Math.min(10, Math.max(3, full)).toFixed(1);
    let html = "";
    if (n && n > budget) {
      const canLonger = full <= 10.02 && full > d + 0.05 && full <= (v.ref_dur || 0) + 0.05;
      html = `<div class="callout">这段话有 ${n} 字，但片段只有 ${d.toFixed(1)} 秒，大约只装得下 ${budget} 字。
        文字和声音对不上，合成时就会念错字、读错声调。${canLonger
          ? `建议把片段拉长到 ${need} 秒（这段文字正好对应 ${need} 秒左右）。<button type="button" class="small" id="ve_fitlong" style="margin-left:6px">用 ${need} 秒</button>`
          : `把文字删到 ${budget} 字左右（说成什么样就写什么样），或者换成一段文字对得上的音频。<button type="button" class="small" id="ve_fitgo" style="margin-left:6px">帮我删到 ${budget} 字</button>`}</div>`;
    } else if (n && n < d * 2.2) {
      html = `<div class="callout">文字只有 ${n} 字，片段却有 ${d.toFixed(1)} 秒，可能少写了几句。
        写全一点，声音会更像。</div>`;
    }
    box.innerHTML = html;
    const g = $("#ve_fitgo");
    if (g) g.onclick = () => { $("#ve_text").value = cutToBudget(val("ve_text"), budget); fitTip(); };
    const gl = $("#ve_fitlong");
    if (gl) gl.onclick = () => {
      $("#ve_e").value = (val("ve_s") + need).toFixed(1);
      updLen(); fitTip();
    };
  };
  $("#ve_text").oninput = fitTip;
  $("#ve_s").addEventListener("input", fitTip); $("#ve_e").addEventListener("input", fitTip);
  fitTip();
  let stopT = null;
  $("#ve_play").onclick = () => {
    clearInterval(stopT);
    ref.currentTime = val("ve_s"); ref.play();
    stopT = setInterval(() => { if (ref.currentTime >= val("ve_e")) { ref.pause(); clearInterval(stopT); } }, 50);
  };
  const save = async (quiet) => {
    const body = { name: $("#ve_name").value, note: $("#ve_note").value, clip: { start: val("ve_s"), end: val("ve_e"), text: $("#ve_text").value } };
    if ($("#ve_base")) body.base = $("#ve_base").value;
    const nv = await api("/api/voices/" + v.id, { method: "PUT", json: body });
    Object.assign(v, nv);
    fitTip();  // 保存后语速、片段长度都变了，预算要重算
    if (!quiet) toast("已保存");
    return nv;
  };
  $("#ve_save").onclick = async () => { try { await save(); await loadVoices(); drawVoiceGrid(m); } catch (x) { toast(x.message, true); } };
  $("#ve_asr").onclick = async () => {
    try {
      await save(true);
      $("#ve_asr").disabled = true; $("#ve_asr_s").textContent = "识别中（第一次要加载识别模型，约 20 秒）…";
      const { job } = await api("/api/voices/" + v.id + "/asr", { method: "POST" });
      const r = await trackJob(job, (j) => $("#ve_asr_s").textContent = j.msg);
      $("#ve_text").value = r.text || "";
      $("#ve_asr_s").textContent = r.text
        ? `识别完成（${r.dur || "?"} 秒的音频，听出 ${r.chars || countText(r.text)} 字），请检查有没有错字，然后点保存`
        : "没识别出文字，请手动填写";
      fitTip();
    } catch (x) {
      $("#ve_asr_s").textContent = "识别失败";
      toast(x.message, true);
    }
    $("#ve_asr").disabled = false;
  };
  $("#ve_use").onclick = () => { store.set("voice", v.id); location.hash = "tts"; };
  $("#ve_del").onclick = async () => {
    if (!confirm("确定删除“" + v.name + "”？删除后不能恢复（已经生成的作品不受影响）。")) return;
    await api("/api/voices/" + v.id, { method: "DELETE" });
    curVoice = ""; pages.voices(m);
  };
}

/* ---------------- 页面：配音（文字 → 声音；自然语气 / 带情绪 自动选择） ---------------- */
const SESSION = { tts: [], seed: [] };
function drawTakes(key) {
  const el = $("#takes");
  if (!el) return;
  el.innerHTML = SESSION[key].length ? SESSION[key].map((r, i) => takeHTML(r, i === 0)).join("") :
    `<div class="empty">生成的音频会出现在这里，全部作品也会保存在“作品库”。</div>`;
}

const EMO = ["开心", "生气", "悲伤", "害怕", "厌恶", "低落", "惊讶", "平静"];

/* 页面顶部的一排小标签，用来在"同一件事的两种做法"之间切换。
   比如"变声"底下有两条路：用文字合成（mix）和用真人录音变声（seed）。
   以前这两条路是左栏里两个独立条目，得记住哪个是哪个；
   现在摆在一起，点一下就切过去。 */
function pageTabs(cur, tabs) {
  return `<div class="tabs">${tabs.map(([id, label]) =>
    `<button data-tab="${id}" class="${id === cur ? "on" : ""}">${label}</button>`).join("")}</div>`;
}
function bindTabs(m, cur) {
  $$(".tabs [data-tab]", m).forEach((b) => b.onclick = () => {
    if (b.dataset.tab === cur) return;
    location.hash = b.dataset.tab;
  });
}
pages.tts = async (m) => {
  await loadVoices();
  const sel = store.get("voice", VOICES[0]?.id);
  const p = store.get("tts_p", {});
  const vec = p.vec || [0, 0, 0, 0, 0, 0, 0, 0];
  let mode = p.mode || "none", emoAudio = null;
  m.innerHTML = `<div class="page-head"><div><h1>配音</h1>
    <p>选一个声音，贴上文案，点开始。要让念出来像在说话，点文案下面的「收拾文案」。</p></div>
    <button class="ghost" id="t_more">更多设置</button></div>
    <div class="cols"><div><div class="panel">
      <label class="f"><span>声音</span><select id="t_voice">${voiceOptions(sel)}</select></label>
      <div id="t_warn"></div>
      <label class="f"><span>文案<em id="t_count"></em></span>
        <textarea class="script" id="t_text" placeholder="把要配音的文字贴在这里。">${esc(store.get("tts_text", ""))}</textarea></label>
      ${pauseBar("t_text")}
      ${slider("t_speed", "语速", 0.6, 1.6, 0.05, p.speed ?? 1.0, (v) => v.toFixed(2) + "×")}
      <details class="adv" id="t_daily_adv"><summary>更多设置<em>语气模式、停顿、句尾升降调…</em></summary>
      ${slider("t_gap", "每句之间默认停顿", 0, 5.0, 0.1, p.gap ?? 0.3, (v) => Math.round(v * 1000) + "ms", "每个标点之间的最短气口")}
      <label class="f"><span>语气</span><div class="seg" id="t_mode">
        <button data-m="none">自然（推荐）</button><button data-m="auto">按文案自动判断</button><button data-m="audio">模仿一段音频</button>
        <button data-m="text">用一句话描述</button><button data-m="vector">手动调情绪</button></div></label>
      <p class="hint" id="t_mode_h" style="margin-top:-6px"></p>
      <div id="t_sub"></div>
      <label class="row" id="t_punc_row" style="margin:-4px 0 10px"><input type="checkbox" id="t_punc" ${p.punc !== false ? "checked" : ""}>
        <span>按标点停顿<span class="hint">（逗号停短、句号问号停长；不勾就只有一个平均的气口）</span></span></label>
      <div id="t_gsvinton">${slider("t_inton", "句尾升降调", 0, 2, 0.1, p.intonation ?? 1.0, (v) => v <= 0 ? "关" : Math.round(v * 100) + "%", "问号上扬、感叹号加重、句号收住、省略号拖下去。这个引擎拿到标点不会真的变调，全靠这里补；听着句尾夸张就往下拉到 0")}</div>
      <div id="t_idxinton">${slider("t_inton_i", "句尾升降调", 0, 2, 0.1, p.intonation_i ?? 0.6, (v) => v <= 0 ? "关" : Math.round(v * 100) + "%", "这个引擎自己会按标点起伏，这里是在拼段时再补一点，免得每小段都收成句号的味道。觉得句尾夸张就拉到 0")}</div>
      <div id="t_emo_only">${slider("t_alpha", "情绪强度", 0, 1, 0.05, p.alpha ?? 0.8, (v) => Math.round(v * 100) + "%")}
        <label class="row" style="margin-bottom:12px"><input type="checkbox" id="t_rand" ${p.rand ? "checked" : ""}> <span>多一点随机变化<span class="hint">（会稍微不像原声）</span></span></label></div>
      <details class="adv" id="t_adv"><summary>参数（一般不用动）</summary>
        <div id="t_gsvadv">
          <label class="f"><span>用哪个模型</span><select id="t_base">
            <option value="auto">自动（训练过的声音用专属模型）</option>
            <option value="v2ProPlus">通用模型 A（稳）</option><option value="v5">通用模型 B（更贴近参考音色）</option></select></label>
          <div class="grid2">${slider("t_temp", "随机度", 0.3, 1.5, 0.05, p.temperature ?? 1.0, (v) => v.toFixed(2), "高=起伏大")}
          ${slider("t_rep", "防复读", 1.0, 2.0, 0.05, p.rep ?? 1.35, (v) => v.toFixed(2), "吞字/重复时调高")}
          ${slider("t_topk", "top_k", 1, 50, 1, p.top_k ?? 15)}
          ${slider("t_topp", "top_p", 0.1, 1, 0.05, p.top_p ?? 1.0, (v) => v.toFixed(2))}</div>
          <div class="grid2"><label class="f"><span>长文本怎么切</span><select id="t_split">
            <option value="cut5">按标点符号切（推荐）</option><option value="cut1">每四句一段</option>
            <option value="cut2">每 50 字一段</option><option value="cut3">按中文句号切</option><option value="cut0">不切</option></select></label>
          <label class="f"><span>随机种子<em>-1 = 每次不同</em></span><input type="number" id="t_seed" value="${p.seed ?? -1}"></label></div>
        </div>
        <div id="t_idxadv">
          <p class="hint" style="margin:0 0 8px">带情绪的配音用的是另一套引擎，参数也是它自己的。默认值就是它本来的设置，不用动。</p>
          <div class="grid2">${slider("t_itemp", "随机度", 0.1, 2, 0.05, p.itemp ?? 0.8, (v) => v.toFixed(2), "高=起伏大、也更容易念飘")}
          ${slider("t_irep", "防复读", 1, 20, 0.5, p.irep ?? 10, (v) => v.toFixed(1), "吞字、重复一句时调高")}
          ${slider("t_itopk", "top_k", 0, 100, 1, p.itopk ?? 30)}
          ${slider("t_itopp", "top_p", 0.1, 1, 0.01, p.itopp ?? 0.8, (v) => v.toFixed(2))}</div>
        </div>
      </details>
      </details>
      ${previewBox("t_con")}
      ${consoleBar("t_con", "开始配音")}
    </div></div>
    <div><div class="panel"><h2>本次生成</h2><div class="takes" id="takes"></div></div></div></div>`;
  $("#t_split").value = p.split || "cut5";
  $("#t_base").value = p.base || "auto";
  const MODEH = {
    none: "用这个声音本来的说话方式，速度最快，适合大段旁白。训练过的声音会自动用专属模型。",
    audio: "放一段带着你想要语气的音频（谁说的都行），只学语气，不学音色。",
    vector: "手动拉高想要的情绪。",
    text: "比如写“压低声音，紧张又害怕”。",
    auto: "程序读你的文案，自己判断该用什么情绪。",
  };
  const drawSub = () => {
    $$("#t_mode button").forEach((b) => b.classList.toggle("on", b.dataset.m === mode));
    $("#t_mode_h").textContent = MODEH[mode] + (mode !== "none" ? " 带情绪的配音会慢一些，建议一次一两句。" : "");
    $("#t_emo_only").hidden = mode === "none";
    $("#t_gsvinton").hidden = mode !== "none";
    $("#t_idxinton").hidden = mode === "none";
    // “更多参数”两种模式都有，只是参数不是同一套：自然语气是本地配音引擎的，
    // 带情绪的是情绪引擎自己的（采样参数、分句长度）
    $("#t_adv").hidden = false;
    $("#t_gsvadv").hidden = mode !== "none";
    $("#t_idxadv").hidden = mode === "none";
    const s = $("#t_sub");
    if (mode === "audio") { s.innerHTML = `<div class="f" style="margin-bottom:14px"><div id="t_rec"></div></div>`; mountRecorder($("#t_rec"), (r) => emoAudio = r ? r.path : null); emoAudio = null; }
    else if (mode === "vector") s.innerHTML = `<div class="grid4" style="margin-bottom:8px">${EMO.map((n, i) => slider("t_v" + i, n, 0, 1, 0.05, vec[i], (v) => v.toFixed(2))).join("")}</div>`;
    else if (mode === "text") s.innerHTML = `<label class="f"><span>情绪描述</span><input type="text" id="t_emotext" value="${esc(p.emotext || "")}" placeholder="比如：压低声音，紧张又害怕"></label>`;
    else s.innerHTML = "";
    bindSliders(s);
  };
  $$("#t_mode button").forEach((b) => b.onclick = () => { mode = b.dataset.m; drawSub(); });
  drawSub(); bindSliders(m);
  // 「更多设置」：默认收着。配音页平时只有 6 个控件，
  // 需要调语气、句尾升降调这些的人自己点开。
  const adv = $("#t_daily_adv");
  const more = $("#t_more");
  more.onclick = () => {
    const open = !adv.open;
    adv.open = open;
    more.textContent = open ? "收起设置" : "更多设置";
    if (open) adv.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };
  const cnt = () => {
    const t = $("#t_text").value;
    const noPunc = t.trim() && !isPunctuated(t);
    $("#t_count").innerHTML = countText(t) + " 字" + (noPunc ? ` <em style="color:#b87407;font-style:normal">· 稿子还没断句，点下面「收拾文案」让程序按语气断一下</em>` : "");
    store.set("tts_text", t);
  };
  $("#t_text").oninput = cnt; cnt();
  bindPauseBar(m);
  const warn = () => {
    const v = VOICES.find((x) => x.id === $("#t_voice").value);
    if (!v) { $("#t_warn").innerHTML = ""; return; }
    const ck = v.clip_check || {};
    if (!(v.clip && v.clip.text)) {
      $("#t_warn").innerHTML = `<div class="callout">这个声音的参考片段还没填文字，效果会差一些。去「声音」页点“自动识别文字”就行。</div>`;
    } else if (ck.too_long) {
      $("#t_warn").innerHTML = `<div class="callout">这个声音的参考文字（${ck.chars} 字）比参考片段（${ck.sec} 秒）长太多，
        合成时会念错字、读错声调。去「声音」页把文字删到 ${ck.budget} 字左右，或者把片段拉长。</div>`;
    } else {
      $("#t_warn").innerHTML = "";
    }
  };
  $("#t_voice").onchange = () => { store.set("voice", $("#t_voice").value); warn(); };
  warn();
  drawTakes("tts");
  // 按当前选的参数组装请求（语速、语气、模型都算进去了），试听和正式生成共用
  const buildBody = () => {
    const v8 = mode === "vector" ? EMO.map((_, i) => val("t_v" + i)) : vec;
    const emotext = mode === "text" ? $("#t_emotext").value : (p.emotext || "");
    const params = { mode, speed: val("t_speed"), gap: val("t_gap"), alpha: val("t_alpha"), rand: val("t_rand"), vec: v8, emotext,
      base: val("t_base"), temperature: val("t_temp"), rep: val("t_rep"), top_k: val("t_topk"), top_p: val("t_topp"), split: val("t_split"), seed: val("t_seed"),
      punc: val("t_punc"), intonation: val("t_inton"), intonation_i: val("t_inton_i"),
      // 真人感和房间感**不再给用户开关**（2026-11-18 删）。
      // 这两样是"像真人"的必要条件，不是可选项——
      // 给用户一个能拉成 0 的滑块，等于给了一个"把效果拉坏"的按钮。
      // 现在固定用标定好的值：气口 + 底噪 + 动态一起上。
      human: AUTO_HUMAN, room: AUTO_ROOM,
      itemp: val("t_itemp"), irep: val("t_irep"), itopk: val("t_itopk"), itopp: val("t_itopp") };
    const voice_id = val("t_voice"), text = val("t_text");
    if (!text.trim()) throw new Error("请先在文案里写一句话");
    let body;
    if (mode === "none") {
      body = { voice_id, text, base: params.base, speed: params.speed, interval: params.gap,
        temperature: params.temperature, top_k: params.top_k, top_p: params.top_p, rep: params.rep, split: params.split, seed: params.seed,
        punc: params.punc, intonation: params.intonation, human: params.human, room: params.room };
    } else {
      if (mode === "audio" && !emoAudio) throw new Error("请先放一段语气参考音频");
      if (mode === "vector" && v8.every((x) => x === 0)) throw new Error("情绪都是 0，至少拉高一个");
      if (mode === "text" && !emotext.trim()) throw new Error("请写一句情绪描述");
      body = { voice_id, text, emo_mode: mode, emo_audio: emoAudio, emo_alpha: params.alpha,
        emo_vector: v8, emo_text: emotext, duration_factor: +(1 / params.speed).toFixed(3), interval_silence: Math.round(params.gap * 1000), use_random: params.rand,
        punc: params.punc, intonation: params.intonation_i, human: params.human, room: params.room,
        temperature: params.itemp, repetition_penalty: params.irep, top_k: params.itopk, top_p: params.itopp };
    }
    return { params, body, mode };
  };
  $("#t_con_go").onclick = () => {
    let r;
    try { r = buildBody(); } catch (e) { toast(e.message, true); return; }
    store.set("tts_p", r.params);
    Object.assign(p, r.params);
    const url = r.mode === "none" ? "/api/gen/gsv" : "/api/gen/index";
    runJob("t_con", () => api(url, { json: r.body }), (x) => { SESSION.tts.unshift(x); drawTakes("tts"); },
      (x) => showPreview("t_con", x));
  };
  bindPreview("t_con", () => {
    let r;
    try { r = buildBody(); } catch (e) { toast(e.message, true); return null; }
    const url = r.mode === "none" ? "/api/preview/gsv" : "/api/preview/index";
    return () => api(url, { json: r.body });
  }, (x) => showPreview("t_con", x));
};
pages.gsv = pages.index = (m) => { location.hash = "tts"; };

/* ---------------- 页面：声音合成（左：谁的声音 ＋ 右：什么语气） ---------------- */
SESSION.mix = [];
pages.mix = async (m) => {
  await loadVoices();
  const p = store.get("mix_p", {});
  let voiceId = store.get("voice", VOICES[0]?.id);
  if (!VOICES.find((v) => v.id === voiceId)) voiceId = VOICES[0]?.id;
  let toneSrc = p.toneSrc || "lib", toneVoice = p.toneVoice || "", toneUp = null, say = p.say || "new";
  if (!VOICES.find((v) => v.id === toneVoice)) toneVoice = (VOICES.find((v) => v.id !== voiceId) || VOICES[0])?.id || "";
  m.innerHTML = `<div class="page-head"><div><h1>变声</h1>
    <p>两条路：左边用文字合成，右边用你自己念的录音换音色。</p></div></div>
    ${pageTabs("mix", [["mix", "用文字合成"], ["seed", "用真人录音变声"]])}
    <p class="hint" style="margin:-4px 0 14px">左边选“谁的声音”，右边选“什么语气”，合成出用左边的嗓音、带着右边说话味道的配音。语气可以来自声音库里的另一个人，也可以现场录一段或上传一段。</p>
    <div class="mixer">
      <section class="panel mix-side"><h2>声音（音色）</h2><p class="hint">听起来是谁在说话</p>
        <select id="x_voice">${voiceOptions(voiceId)}</select><div id="x_vprev" class="mix-prev"></div></section>
      <div class="mix-plus" aria-hidden="true">＋</div>
      <section class="panel mix-side"><h2>语气</h2><p class="hint">说话的情绪、节奏、腔调学谁</p>
        <div class="seg" id="x_tsrc"><button data-s="lib">从声音库选</button><button data-s="up">录一段 / 上传</button></div>
        <div id="x_tbox" style="margin-top:12px"></div></section>
    </div>
    <div class="cols" style="margin-top:18px"><div><div class="panel">
      <div id="x_textbox"><label class="f"><span>说什么<em id="x_count"></em></span>
        <textarea class="script" id="x_text" style="min-height:150px" placeholder="写下要说的话。一次一两句，语气最容易学像。">${esc(store.get("mix_text", ""))}</textarea></label>
        ${pauseBar("x_text", { slim: true })}</div>
      <label class="f"><span>说哪段话</span><div class="seg" id="x_say"><button data-k="new">用我写的文案</button><button data-k="orig">用右边音频里的话</button></div></label>
      <p class="hint" id="x_say_h" style="margin-top:-6px"></p>
      <div id="x_newopts">
        <div class="grid2">${slider("x_alpha", "语气浓度", 0.1, 1, 0.05, p.alpha ?? 0.7, (v) => Math.round(v * 100) + "%", "越高越像右边。调太高会把音色也带跑，听着就别扭")}
        ${slider("x_speed", "语速", 0.6, 1.6, 0.05, p.speed ?? 1.0, (v) => v.toFixed(2) + "×")}</div>
        <details class="adv" id="x_daily"><summary>更多设置<em>停顿、句尾升降调…</em></summary>
        ${slider("x_gap", "每句之间最短停顿", 0, 5.0, 0.05, p.gap ?? 0.3, (v) => Math.round(v * 1000) + "ms", "只说“最少停这么久”，逗号句号该更长的地方还是更长")}
        <label class="row" id="x_punc_row" style="margin:-4px 0 10px"><input type="checkbox" id="x_punc" ${p.punc !== false ? "checked" : ""}>
          <span>按标点停顿<span class="hint">（这个引擎按标点分句，但每句之间停得一样长；勾上就逗号停短、句号问号停长）</span></span></label>
        ${slider("x_inton", "句尾升降调", 0, 2, 0.1, p.intonation ?? 0.6, (v) => v <= 0 ? "关" : Math.round(v * 100) + "%", "这个引擎自己会按标点起伏，这里是在拼段时再补一点，免得每小段都收成句号的味道。觉得句尾夸张就拉到 0")}
        <details class="adv" id="x_iadv"><summary>参数（一般不用动）</summary>
          <div class="grid2">${slider("x_temp", "随机度", 0.1, 2, 0.05, p.temp ?? 0.8, (v) => v.toFixed(2), "高=起伏大、也更容易念飘")}
          ${slider("x_repx", "防复读", 1, 20, 0.5, p.repx ?? 10, (v) => v.toFixed(1), "吞字、重复一句时调高")}
          ${slider("x_topk", "top_k", 0, 100, 1, p.topk ?? 30)}
          ${slider("x_topp", "top_p", 0.1, 1, 0.01, p.topp ?? 0.8, (v) => v.toFixed(2))}</div>
        </details></details></div>
      <div id="x_origopts">${slider("x_steps", "精细度", 10, 100, 5, p.steps ?? 40, (v) => v + " 步", "越高越好越慢")}
        <details class="adv"><summary>更多设置</summary>
          <div class="grid2">${slider("x_cfg", "像不像本人", 0.3, 1, 0.05, p.cfg ?? 0.7, (v) => v.toFixed(2), "高=音色更像，偶尔会念得不清楚")}
          ${slider("x_pitch", "整体升降调", -12, 12, 1, p.pitch ?? 0, (v) => (v > 0 ? "+" : "") + v + " 半音", "换完觉得声音偏高或偏低就调这里")}</div>
        </details></div>
      ${previewBox("x_con")}
      ${consoleBar("x_con", "开始合成")}
    </div></div>
    <div><div class="panel"><h2>本次生成</h2><div class="takes" id="takes"></div></div></div></div>`;
  bindTabs(m, "mix");

  const prev = (v, which) => v ? `<audio controls preload="none" src="${v.ref_url}"></audio><div class="hint">${esc(v.note || "")} ${which}</div>` : "";
  const drawVoice = () => { const v = VOICES.find((x) => x.id === voiceId); $("#x_vprev").innerHTML = prev(v, ""); };
  const drawTone = () => {
    $$("#x_tsrc button").forEach((b) => b.classList.toggle("on", b.dataset.s === toneSrc));
    const box = $("#x_tbox");
    if (toneSrc === "lib") {
      box.innerHTML = `<select id="x_tvoice">${voiceOptions(toneVoice)}</select><div class="mix-prev">${prev(VOICES.find((x) => x.id === toneVoice), "")}</div>`;
      $("#x_tvoice").onchange = (e) => { toneVoice = e.target.value; drawTone(); };
    } else {
      box.innerHTML = `<div id="x_rec"></div>`;
      mountRecorder($("#x_rec"), (r) => toneUp = r, { tip: "用想要的语气说一段，谁说都行" });
      toneUp = null;
    }
  };
  const drawSay = () => {
    $$("#x_say button").forEach((b) => b.classList.toggle("on", b.dataset.k === say));
    $("#x_textbox").hidden = $("#x_newopts").hidden = say !== "new";
    $("#x_origopts").hidden = say === "new";
    $("#x_say_h").textContent = say === "new"
      ? "用左边的嗓音、右边的语气，念你写的文案。"
      : "把右边那段音频原样换成左边的嗓音：说的内容、停顿、语气都保持右边的，只换音色。最自然，但只能说右边音频里已有的话。";
  };
  $("#x_voice").onchange = (e) => { voiceId = e.target.value; store.set("voice", voiceId); drawVoice(); };
  $$("#x_tsrc button").forEach((b) => b.onclick = () => { toneSrc = b.dataset.s; drawTone(); });
  $$("#x_say button").forEach((b) => b.onclick = () => { say = b.dataset.k; drawSay(); });
  const cnt = () => {
    const t = $("#x_text").value;
    const noPunc = t.trim() && !isPunctuated(t);
    $("#x_count").innerHTML = countText(t) + " 字" + (noPunc ? ` <em style="color:#b87407;font-style:normal">· 标点很少，点下面的“加标点”让大模型按语气断一下</em>` : "");
    store.set("mix_text", t);
  };
  $("#x_text").oninput = cnt; cnt();
  bindPauseBar(m);
  bindSliders(m); drawVoice(); drawTone(); drawSay(); drawTakes("mix");

  // 把“谁的嗓音 + 什么语气 + 说什么”组装成请求，试听和正式合成共用
  const mixBuild = () => {
    if (!voiceId) throw new Error("声音库是空的，请先去「声音」页添加声音");
    let tonePath, toneName;
    if (toneSrc === "lib") {
      const tv = VOICES.find((x) => x.id === toneVoice);
      if (!tv) throw new Error("请在右边选一个语气来源");
      tonePath = (say === "new" ? "voices/" + tv.id + "/ref_15.wav" : "voices/" + tv.id + "/ref.wav"); toneName = tv.name;
    } else {
      if (!toneUp) throw new Error("请在右边录一段或上传一段语气音频");
      tonePath = toneUp.path; toneName = toneUp.name || "上传的音频";
    }
    const vName = (VOICES.find((x) => x.id === voiceId) || {}).name || "";
    if (say === "new") {
      const text = val("x_text");
      if (!text.trim()) throw new Error("请先写要说的话");
      return { kind: "index", toneName, body: { voice_id: voiceId, text, emo_mode: "audio", emo_audio: tonePath,
        emo_alpha: val("x_alpha"), duration_factor: +(1 / val("x_speed")).toFixed(3), tone_name: toneName,
        interval_silence: Math.round(val("x_gap") * 1000), intonation: val("x_inton"), punc: val("x_punc"),
        human: AUTO_HUMAN, room: AUTO_ROOM,
        temperature: val("x_temp"), repetition_penalty: val("x_repx"), top_k: val("x_topk"), top_p: val("x_topp") } };
    }
    return { kind: "seed", toneName, body: { voice_id: voiceId, source: tonePath, mode: "v1", diffusion_steps: val("x_steps"),
      cfg_rate: val("x_cfg"), pitch: val("x_pitch"),
      text: "（" + toneName + " 的原话 → " + vName + " 的声音）" } };
  };
  $("#x_con_go").onclick = () => {
    let r;
    try { r = mixBuild(); } catch (e) { toast(e.message, true); return; }
    store.set("mix_p", { toneSrc, toneVoice, say, alpha: val("x_alpha"), speed: val("x_speed"), steps: val("x_steps"),
      gap: val("x_gap"), intonation: val("x_inton"), punc: val("x_punc"), temp: val("x_temp"), repx: val("x_repx"),
      topk: val("x_topk"), topp: val("x_topp"), cfg: val("x_cfg"), pitch: val("x_pitch"),
      human: AUTO_HUMAN, room: AUTO_ROOM });
    const req = r.kind === "index"
      ? () => api("/api/gen/index", { json: { ...r.body, label: "声音合成" } })
      : () => api("/api/gen/seed", { json: { ...r.body, label: "声音合成" } });
    runJob("x_con", req, (x) => { SESSION.mix.unshift(x); drawTakes("mix"); }, (x) => showPreview("x_con", x));
  };
  bindPreview("x_con", () => {
    let r;
    try { r = mixBuild(); } catch (e) { toast(e.message, true); return null; }
    // 说右边那段原话的情况没法只做开头，整段本来就短，直接走正式接口
    if (r.kind === "seed") return () => api("/api/preview/seed", { json: r.body });
    return () => api("/api/preview/index", { json: r.body });
  }, (x) => showPreview("x_con", x));
};

/* ---------------- 页面：真人变声 ---------------- */
pages.seed = async (m) => {
  await loadVoices();
  const sel = store.get("voice", VOICES[0]?.id);
  const p = store.get("seed_p", {});
  let mode = p.mode || "v1", src = null;
  m.innerHTML = `<div class="page-head"><div><h1>变声</h1>
    <p>你自己把文案念一遍，程序只把音色换成目标声音，停顿、气口、情绪全是你自己的——这是听起来最不像 AI 的方式。</p></div></div>
    ${pageTabs("seed", [["mix", "用文字合成"], ["seed", "用真人录音变声"]])}
    <div class="cols"><div><div class="panel">
      <label class="f"><span>换成谁的声音</span><select id="s_voice">${voiceOptions(sel)}</select></label>
      <div class="f"><span style="font-weight:600;font-size:13px;display:block;margin-bottom:6px">你念的音频</span><div id="s_rec"></div></div>
      <details class="adv"><summary>更多设置<em>变声方式、精细度、语速…</em></summary>
      <label class="f"><span>变声方式</span><div class="seg" id="s_mode"><button data-m="v1">只换音色（推荐）</button><button data-m="v2">音色和口音一起换</button></div></label>
      <p class="hint" id="s_mode_h"></p>
      <div class="grid2">${slider("s_steps", "精细度", 10, 100, 5, p.steps ?? 30, (v) => v + " 步", "越高越好越慢")}
      ${slider("s_speed", "语速", 0.7, 1.4, 0.05, p.speed ?? 1.0, (v) => v.toFixed(2) + "×")}</div>
      <div id="s_v1opts"><label class="row" style="margin-bottom:10px"><input type="checkbox" id="s_f0" ${p.f0 ? "checked" : ""}> <span>唱歌模式<span class="hint">（保留音高，适合唱歌；说话不用勾）</span></span></label>
      <div id="s_pitchbox">${slider("s_pitch", "升降调", -12, 12, 1, p.pitch ?? 0, (v) => (v > 0 ? "+" : "") + v + " 半音")}</div></div>
      </details>
      ${previewBox("s_con")}
      ${consoleBar("s_con", "开始变声")}
    </div></div>
    <div><div class="panel"><h2>本次生成</h2><div class="takes" id="takes"></div></div></div></div>`;
  bindTabs(m, "seed");
  mountRecorder($("#s_rec"), (r) => src = r ? r.path : null, { tip: "找个安静的地方，按平时说话的感觉念" });
  const drawMode = () => {
    $$("#s_mode button").forEach((b) => b.classList.toggle("on", b.dataset.m === mode));
    $("#s_mode_h").textContent = mode === "v1" ? "保留你自己的说话方式，只换音色，最自然。" : "连目标声音的口音、说话习惯也一起学过去，更像本人但偶尔会不稳。";
    $("#s_v1opts").hidden = mode !== "v1";
    $("#s_pitchbox").hidden = !$("#s_f0").checked;
  };
  $$("#s_mode button").forEach((b) => b.onclick = () => { mode = b.dataset.m; drawMode(); });
  $("#s_f0").onchange = drawMode;
  bindSliders(m); drawMode();
  $("#s_voice").onchange = () => store.set("voice", $("#s_voice").value);
  drawTakes("seed");
  const seedBody = () => {
    if (!src) throw new Error("请先录音或上传你念的音频");
    return { voice_id: val("s_voice"), source: src, mode, diffusion_steps: val("s_steps"), length_adjust: +(1 / val("s_speed")).toFixed(3),
      f0: mode === "v1" && val("s_f0"), pitch: val("s_pitch"), convert_style: true };
  };
  $("#s_con_go").onclick = () => {
    let body;
    try { body = seedBody(); } catch (e) { toast(e.message, true); return; }
    store.set("seed_p", { mode, steps: val("s_steps"), speed: val("s_speed"), f0: val("s_f0"), pitch: val("s_pitch") });
    runJob("s_con", () => api("/api/gen/seed", { json: body }), (r) => { SESSION.seed.unshift(r); drawTakes("seed"); },
      (x) => showPreview("s_con", x));
  };
  bindPreview("s_con", () => {
    let body;
    try { body = seedBody(); } catch (e) { toast(e.message, true); return null; }
    return () => api("/api/preview/seed", { json: body });
  }, (x) => showPreview("s_con", x));
};

/* ---------------- 页面：训练专属声音 ---------------- */
let curTrain = null;
const TSTEP = { queued: 1, prepping: 1, prep_failed: 1, review: 2, queued_train: 3, training: 3, train_failed: 3, done: 4 };
pages.train = async (m) => {
  if (curTrain) return drawTrainProject(m, curTrain);
  const list = await api("/api/train");
  const stName = { queued: "排队中", prepping: "处理素材中", prep_failed: "素材处理失败", review: "等你校对", queued_train: "等待训练", training: "训练中", train_failed: "训练失败", done: "已完成" };
  m.innerHTML = `<div class="page-head"><div><h1>声音</h1>
    <p>把一个人的长音频（10 分钟到 1 小时最好）交给程序，它会自动去掉背景音乐、切成小段、听写文字，然后训练出只属于这个声音的模型。训练好的声音会自动进入声音库。</p></div></div>
    ${pageTabs("train", [["voices", "声音库"], ["train", "训练专属声音"]])}
    <div class="cols"><div><div class="panel"><h2>我的训练</h2>
      ${list.length ? `<table class="list"><tr><th>名字</th><th>素材</th><th>状态</th><th>创建时间</th><th></th></tr>
        ${list.map((t) => `<tr><td><b>${esc(t.name)}</b></td><td>${t.minutes ? t.minutes + " 分钟" : (t.files || []).length + " 个文件"}</td>
        <td><span class="tag ${t.status === "done" ? "teal" : /failed/.test(t.status) ? "red" : "gold"}">${stName[t.status] || t.status}</span></td>
        <td class="muted">${esc(t.created)}</td><td style="white-space:nowrap"><button class="small" data-t="${t.id}">打开</button> <button class="small ghost danger" data-tdel="${t.id}" data-name="${esc(t.name)}">删除</button></td></tr>`).join("")}</table>`
        : `<div class="empty">还没有训练过。在右边上传一个人的长音频开始。</div>`}
    </div></div>
    <div><div class="panel"><h2>新建训练</h2>
      <label class="f"><span>声音名字</span><input type="text" id="t_name" placeholder="比如：老张解说"></label>
      <div class="f"><span style="font-weight:600;font-size:13px;display:block;margin-bottom:6px">长音频素材<em class="hint" style="font-weight:400">可以多选，视频文件也可以</em></span>
        <div class="drop" id="t_drop">把文件拖到这里 / 点击选择<br><span class="hint" id="t_files">还没选文件</span></div>
        <input type="file" id="t_file" multiple accept="audio/*,video/*" hidden></div>
      <label class="row" style="margin-bottom:8px"><input type="checkbox" id="t_uvr" checked> <span>去掉背景音乐和音效</span></label>
      <label class="row" style="margin-bottom:8px"><input type="checkbox" id="t_strong" checked> <span>去掉背景里其他人的声音<span class="hint">（解说视频里的原片对白、歌曲人声）</span></span></label>
      <label class="row" style="margin-bottom:8px"><input type="checkbox" id="t_dr" checked> <span>去掉混响和回声</span></label>
      <label class="f" style="margin-bottom:12px"><span>专有名词<em>可选，但很有用</em></span>
        <input type="text" id="t_hw" placeholder="人名、片名、地名，用逗号隔开，比如：方世玉，苗翠花，红花会">
        <span class="hint">识别文字时，读音相近的会按这些词纠正，错别字会少很多。</span></label>
      <label class="row" style="margin-bottom:6px"><input type="checkbox" id="t_moss" checked> <span>人声提纯<span class="hint">（最后清一遍残留音效）</span></span></label>
      <p class="hint" style="margin:0 0 14px">四项全开声音最干净，处理时间大约是素材时长的一半。素材本来就是干净录音的话，只留第一项会快很多。</p>
      <button class="primary" id="t_go" disabled>开始处理素材</button>
      <p class="hint">素材要求：同一个人、说话清楚，其他人的声音越少越好。处理过程会占用显卡，期间其他配音会排队。</p>
    </div></div></div>`;
  bindTabs(m, "train");
  $$("[data-t]", m).forEach((b) => b.onclick = () => { curTrain = b.dataset.t; pages.train(m); });
  $$("[data-tdel]", m).forEach((b) => b.onclick = async () => {
    if (!confirm("删除训练“" + b.dataset.name + "”和它的素材？（已经训练好放进声音库的声音不受影响）")) return;
    try { await api("/api/train/" + b.dataset.tdel, { method: "DELETE" }); toast("已删除"); pages.train(m); } catch (x) { toast(x.message, true); }
  });
  let files = [];
  const setFiles = (fl) => { files = [...fl]; $("#t_files").textContent = files.length ? files.map((f) => f.name).join("、") : "还没选文件"; $("#t_go").disabled = !files.length; };
  const drop = $("#t_drop");
  drop.onclick = () => $("#t_file").click();
  $("#t_file").onchange = () => setFiles($("#t_file").files);
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); setFiles(e.dataTransfer.files); };
  $("#t_go").onclick = async () => {
    const fd = new FormData();
    fd.append("name", $("#t_name").value.trim() || "我的声音");
    fd.append("uvr", val("t_uvr") ? "1" : "0"); fd.append("dereverb", val("t_dr") ? "1" : "0"); fd.append("strong", val("t_strong") ? "1" : "0"); fd.append("moss", val("t_moss") ? "1" : "0"); fd.append("hotwords", $("#t_hw").value.trim());
    files.forEach((f) => fd.append("files", f, f.name));
    $("#t_go").disabled = true; $("#t_go").textContent = "上传中…";
    try { const t = await api("/api/train", { method: "POST", body: fd }); curTrain = t.id; pages.train(m); }
    catch (e) { toast(e.message, true); $("#t_go").disabled = false; $("#t_go").textContent = "开始处理素材"; }
  };
};

async function drawTrainProject(m, tid) {
  let t;
  try { t = await api("/api/train/" + tid); } catch (e) { curTrain = null; toast(e.message, true); return pages.train(m); }
  const step = TSTEP[t.status] || 1;
  const steps = ["处理素材", "校对文字", "训练模型", "完成"].map((s, i) => `<div class="${i + 1 < step || t.status === "done" ? "done" : i + 1 === step ? "cur" : ""}">${s}</div>`).join("");
  m.innerHTML = `<div class="page-head"><div><h1>${esc(t.name)}</h1><p class="muted">创建于 ${esc(t.created)} · 素材 ${(t.files || []).length} 个文件${t.minutes ? "，有效人声 " + t.minutes + " 分钟" : ""}</p></div>
    <div class="row"><button class="ghost danger" id="t_del">删除这个训练</button><button class="ghost" id="t_back">返回列表</button></div></div>
    <div style="max-width:1280px"><div class="steps">${steps}</div><div id="t_body"></div></div>`;
  $("#t_back").onclick = () => { curTrain = null; pages.train(m); };
  $("#t_del").onclick = async () => {
    if (!confirm("删除这个训练项目和它的素材？（已经训练好放进声音库的声音不受影响）")) return;
    try { await api("/api/train/" + tid, { method: "DELETE" }); toast("已删除"); curTrain = null; pages.train(m); } catch (x) { toast(x.message, true); }
  };
  const body = $("#t_body");
  const jobId = ["queued", "prepping", "prep_failed"].includes(t.status) ? t.prep_job : t.train_job;

  if (["queued", "prepping", "queued_train", "training"].includes(t.status)) {
    const training = t.status.includes("train");
    const doing = training ? "正在训练" : (t.status === "queued" ? "等待开始" : "正在处理素材");
    body.innerHTML = `<div class="panel"><h2>${doing}</h2>
      <div class="progress"><div id="tp" style="width:0"></div></div><p id="tmsg">请稍候…</p>
      <p class="hint">${training ? "训练大约需要 20~90 分钟（看素材长短）。可以关掉这个页面去做别的，训练会在后台继续；浏览器关掉也不影响，训练完才会退出。" : "人声分离和识别文字需要几分钟到十几分钟。"}</p>
      <details class="adv"><summary>查看详细日志</summary><pre class="log" id="tlog"></pre></details>
      <div class="row" style="margin-top:12px"><button class="danger ghost" id="tcancel">取消</button></div></div>`;
    $("#tcancel").onclick = async () => { if (confirm("确定取消吗？")) { await api("/api/jobs/" + jobId + "/cancel", { method: "POST" }); } };
    try {
      await trackJob(jobId, (j) => {
        const tp = $("#tp"); if (!tp) return;
        tp.style.width = (j.progress || 0) + "%";
        $("#tmsg").textContent = (j.status === "queued" ? "排队中（前面还有任务）" : j.msg) + "  " + Math.round(j.progress || 0) + "%";
        const lg = $("#tlog"); if (lg) { const atBottom = lg.scrollTop + lg.clientHeight >= lg.scrollHeight - 10; lg.textContent = (j.logs || []).join("\n"); if (atBottom) lg.scrollTop = lg.scrollHeight; }
      });
    } catch (e) {
      if (/不存在/.test(e.message)) toast("这一步被中断了（程序重启过），请重新开始这一步", true); else toast(e.message, true);
      if (curTrain === tid && $("#t_body")) {
        // 任务丢失或失败：把状态标成失败后重画
        if (/不存在/.test(e.message)) {
          body.innerHTML = `<div class="panel"><h2>这一步被中断了</h2><p>程序在处理过程中被关闭了。</p>
            <button class="primary" id="tre">${training ? "重新训练" : "重新处理素材"}</button></div>`;
          $("#tre").onclick = async () => { training ? await startTraining(tid, 8, 15) : await api("/api/train/" + tid + "/prep", { method: "POST" }); drawTrainProject(m, tid); };
          return;
        }
      }
    }
    if (curTrain === tid && location.hash.slice(1) === "train") drawTrainProject(m, tid);
    return;
  }

  let errBox = "";
  if (t.status === "prep_failed" || t.status === "train_failed") {
    let err = "";
    try { const j = await api("/api/jobs/" + jobId); err = j.error + "\n\n" + (j.logs || []).slice(-40).join("\n"); } catch { err = "（程序重启过，详细原因在 data\\logs 文件夹里的 job_ 开头的日志）"; }
    errBox = `<div class="panel" style="margin-bottom:18px"><h2>${t.interrupted ? "上次的步骤被中断了" : (t.status === "prep_failed" ? "素材处理失败" : "训练失败")}</h2>
      ${t.interrupted ? `<p class="hint">程序被关掉或点了取消，所以这一步没跑完。素材和校对内容都还在，直接重新开始就行。</p>` : ""}
      <pre class="log">${esc(err)}</pre>
      <p class="hint">如果日志里有 out of memory（显存不足），先关掉其他占显卡的软件（游戏、剪辑软件）再重试。</p>
      ${t.status === "prep_failed" ? `<button class="primary" id="tre">重新处理素材</button>` : `<p>调整下面的校对或轮数后，可以重新开始训练。</p>`}</div>`;
    if (t.status === "prep_failed") {
      body.innerHTML = errBox;
      $("#tre").onclick = async () => { await api("/api/train/" + tid + "/prep", { method: "POST" }); drawTrainProject(m, tid); };
      return;
    }
  }

  if (t.status === "done") {
    body.innerHTML = `<div class="panel"><h2>训练完成</h2><p>“${esc(t.name)}”已经加入声音库，配音时选它就会使用专属模型。</p>
      <div class="row"><button class="primary" id="tuse">去配音试试</button><button id="tvoice">在声音库里查看</button></div></div>`;
    $("#tuse").onclick = () => { store.set("voice", t.voice_id); curTrain = null; location.hash = "tts"; };
    $("#tvoice").onclick = () => { curVoice = t.voice_id; store.set("voice", t.voice_id); curTrain = null; location.hash = "voices"; };
    return;
  }

  // review：校对文字
  const items = t.items || [];
  const nNoisy = items.filter((x) => x.noisy).length;
  const nOther = items.filter((x) => x.other).length;
  const kept = () => items.filter((x) => x.keep).reduce((a, x) => a + x.dur, 0);
  body.innerHTML = errBox + `<div class="cols" style="grid-template-columns:minmax(0,1.6fr) minmax(280px,.6fr)">
    <div class="panel"><h2>校对文字（${items.length} 段）</h2>
      <p class="hint" style="margin-top:-6px">听一下每段，把识别错的字改掉；有杂音、别人说话、笑声的段落取消勾选。改得越准，训练出来越像。不想一段段听也可以直接开始训练。</p>
      ${items.length && items[0].spk !== undefined ? `<div class="callout teal">程序已经认出说话最多的那个人作为要克隆的声音，其他人的声音（原片对白、路人、嘉宾）和背景没去干净的段落都自动取消勾选了：
        <b>${nOther}</b> 段混了别人的声音，<b>${nNoisy}</b> 段有杂音。觉得判断错了可以听一下再勾回来。</div>` : `<div class="callout">这份素材是旧版程序处理的，没有检查“别人的声音”。点右边“用最强去背景重新处理”，会自动找出主讲人、去掉其他人的声音。</div>`}
      <div class="panel" style="padding:12px 14px;margin-bottom:12px;background:#fbfcfd">
        <div class="row"><div class="grow"><label class="f" style="margin:0"><span style="font-size:13px">专有名词<em>人名、片名、地名</em></span>
          <input type="text" id="t_hw2" value="${esc(t.hotwords || "")}" placeholder="比如：方世玉，苗翠花，红花会"></label></div>
          <button class="small" id="t_reasr" style="margin-top:14px">按这些词重新识别</button></div>
        <p class="hint" style="margin:6px 0 0">识别错的字多半是名字。把这部片子里的人名、片名填进去，点重新识别，只重跑文字、不重新处理音频，几分钟就好。改完别忘点“只保存校对”。</p>
      </div>
      <div class="row" style="margin-bottom:8px"><div class="seg" id="tflt"><button data-f="all" class="on">全部</button><button data-f="other">别人的声音（${nOther}）</button><button data-f="noisy">有杂音（${nNoisy}）</button><button data-f="off">没勾选的</button></div></div>
      <table class="list"><tr><th style="width:36px">用</th><th style="width:220px">试听</th><th>文字</th><th style="width:90px">时长</th></tr>
      ${items.map((x, i) => `<tr class="${x.keep ? "" : "off"}" data-i="${i}"><td><input type="checkbox" ${x.keep ? "checked" : ""}></td>
        <td><audio controls preload="none" src="${x.url}"></audio></td><td><input type="text" value="${esc(x.text)}"></td>
        <td class="muted">${x.dur.toFixed(1)}s${x.other ? `<br><span class="tag red">别人的声音</span>` : ""}${x.noisy ? `<br><span class="tag red">有杂音</span>` : ""}${x.gap !== undefined && !x.noisy ? `<br><span class="hint">干净度 ${x.gap}</span>` : ""}</td></tr>`).join("")}
      </table></div>
    <div><div class="panel"><h2>开始训练</h2>
      <p>有效素材：<b id="tmin">${(kept() / 60).toFixed(1)}</b> 分钟</p>
      <div id="tlow"></div>
      ${slider("t_se", "音色训练轮数", 4, 20, 1, 8, (v) => v + " 轮", "默认 8")}
      ${slider("t_ge", "语气训练轮数", 5, 30, 1, 15, (v) => v + " 轮", "默认 15")}
      <p class="hint">轮数不是越多越好，太多反而会“过拟合”变得死板。素材少于 10 分钟时用默认值就好。</p>
      <div class="row"><button class="primary big" id="tgo">保存并开始训练</button></div>
      <div class="row" style="margin-top:10px"><button class="ghost" id="tsave">只保存校对</button></div>
    </div>
    <div class="panel"><h2>听着背景还是不干净？</h2>
      <p class="hint">用最强的方式重新处理一遍：去背景音乐、去掉其他人声、去混响回声、人声提纯，四道全开。会覆盖现在的校对内容。</p>
      <button id="tmax">用最强去背景重新处理</button></div></div></div>`;
  bindSliders(body);
  const lowWarn = () => { const mm = kept() / 60; $("#tmin").textContent = mm.toFixed(1); $("#tlow").innerHTML = mm < 1 ? `<div class="callout">素材少于 1 分钟，训练效果会比较差，建议补充到 10 分钟以上。</div>` : ""; };
  lowWarn();
  $$("tr[data-i]", body).forEach((tr) => {
    const x = items[+tr.dataset.i];
    $("input[type=checkbox]", tr).onchange = (e) => { x.keep = e.target.checked; tr.classList.toggle("off", !x.keep); lowWarn(); };
    $("input[type=text]", tr).oninput = (e) => { x.text = e.target.value; };
  });
  $$("#tflt button").forEach((b) => b.onclick = () => {
    $$("#tflt button").forEach((x) => x.classList.toggle("on", x === b));
    $$("tr[data-i]", body).forEach((tr) => { const x = items[+tr.dataset.i];
      tr.hidden = b.dataset.f === "noisy" ? !x.noisy : b.dataset.f === "other" ? !x.other : b.dataset.f === "off" ? x.keep : false; });
  });
  $("#t_reasr").onclick = async () => {
    const hw = $("#t_hw2").value.trim();
    try {
      const { job } = await api("/api/train/" + tid + "/reasr", { json: { hotwords: hw } });
      toast("开始重新识别，约几分钟");
      trackJob(job).then(() => { toast("识别完成"); drawTrainProject(m, tid); })
        .catch((x) => toast(x.message, true));
    } catch (x) { toast(x.message, true); }
  };
  $("#tmax").onclick = async () => {
    if (!confirm("用最强去背景重新处理？会花一些时间，并覆盖现在的校对内容。")) return;
    try { await api("/api/train/" + tid + "/prep?max_clean=1", { method: "POST" }); drawTrainProject(m, tid); } catch (x) { toast(x.message, true); }
  };
  const saveItems = () => api("/api/train/" + tid + "/items", { method: "PUT", json: { items: items.map((x) => ({ file: x.file, text: x.text, keep: x.keep })) } });
  $("#tsave").onclick = async () => { await saveItems(); toast("校对已保存"); };
  $("#tgo").onclick = async () => {
    try { await saveItems(); await startTraining(tid, val("t_se"), val("t_ge")); drawTrainProject(m, tid); } catch (e) { toast(e.message, true); }
  };
}
async function startTraining(tid, se, ge) { return api("/api/train/" + tid + "/start", { json: { sovits_epochs: se, gpt_epochs: ge } }); }

/* ---------------- 页面：作品库 ---------------- */
pages.outputs = async (m) => {
  const list = await api("/api/outputs");
  const sel = new Set();
  m.innerHTML = `<div class="page-head"><div><h1>作品库</h1><p>所有生成过的音频都在这里，文件保存在 data\\outputs 文件夹，可以直接拖进剪映。</p></div>
    <div class="row"><button id="o_open">打开作品文件夹</button></div></div>
    <div class="panel" style="max-width:1280px">${list.length ? `
      <div class="row" style="margin-bottom:10px"><label class="row"><input type="checkbox" id="o_all"> <span>全选</span></label>
        <span class="hint" id="o_n">共 ${list.length} 个</span><span class="grow"></span>
        <button class="small danger" id="o_delsel" disabled>删除选中</button><button class="small ghost danger" id="o_clear">清空全部作品</button></div>
      <table class="list"><tr><th style="width:30px"></th><th>时间</th><th>方式</th><th>声音</th><th>内容</th><th style="width:240px">试听</th><th></th></tr>
    ${list.map((o) => `<tr><td><input type="checkbox" data-sel="${esc(o.file)}"></td><td class="muted">${esc(o.created || o.name.slice(0, 6))}</td><td>${esc(engName(o.engine))}</td><td>${esc(o.voice || "")}</td>
      <td style="max-width:360px"><div style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(o.text || "")}">${esc(o.text || o.name)}</div></td>
      <td><audio controls preload="none" src="${o.url}" style="width:230px"></audio></td>
      <td><button class="small ghost" data-open="${esc(o.file)}">打开位置</button><button class="small ghost danger" data-del="${esc(o.file)}">删除</button></td></tr>`).join("")}</table>`
    : `<div class="empty">还没有作品。去“配音”生成第一段吧。</div>`}</div>`;
  $("#o_open").onclick = () => api("/api/open", { json: { dir: "outputs" } });
  if (!list.length) return;
  const upd = () => { $("#o_delsel").disabled = !sel.size; $("#o_delsel").textContent = sel.size ? `删除选中（${sel.size}）` : "删除选中"; };
  $$("[data-sel]", m).forEach((c) => c.onchange = () => { c.checked ? sel.add(c.dataset.sel) : sel.delete(c.dataset.sel); upd(); });
  $("#o_all").onchange = (e) => { $$("[data-sel]", m).forEach((c) => { c.checked = e.target.checked; c.onchange(); }); };
  $$("[data-del]", m).forEach((b) => b.onclick = async () => { if (!confirm("删除这个音频？")) return; await api("/api/outputs?file=" + encodeURIComponent(b.dataset.del), { method: "DELETE" }); pages.outputs(m); });
  $("#o_delsel").onclick = async () => { if (!confirm(`删除选中的 ${sel.size} 个音频？删除后不能恢复。`)) return; await api("/api/outputs/delete", { json: { files: [...sel] } }); toast("已删除"); pages.outputs(m); };
  $("#o_clear").onclick = async () => { if (!confirm(`清空全部 ${list.length} 个作品？删除后不能恢复。`)) return; await api("/api/outputs/delete", { json: { all: true } }); toast("已清空"); pages.outputs(m); };
};

/* ---------------- 页面：设置（大模型接口由用户自己填） ---------------- */
pages.settings = async (m) => {
  const st = await api("/api/settings");
  const c = st.llm || {};
  let models = [];
  m.innerHTML = `<div class="page-head"><div><h1>设置</h1>
    <p>这里的接口只有“加标点”一个地方用。填好以后，程序会把文字交给大模型，
      按语气和换气断句——问号上扬、句号收住、逗号换气——而不是每句都机械地加一个逗号。</p></div></div>
    <div class="cols"><div><div class="panel">
      <h2>大模型（用来加标点）</h2>
      <p class="hint">用你自己的账号，填服务地址和令牌就行。地址填域名也可以，程序会自己补成接口地址。
        没有这个也能用，只是“加标点”会用本地模型凑合，节奏一般。</p>
      <label class="f"><span>服务地址<em>填到 /v1 就行，也可以贴完整地址</em></span>
        <input type="text" id="s_url" value="${esc(c.url || "")}" placeholder="填写你所选服务的地址"></label>
      <p class="hint" style="margin:-6px 0 12px">三种格式都认：OpenAI 兼容（<code>/v1</code>，最常见的聚合站）、
        Anthropic（<code>/v1/messages</code>）、Gemini（<code>/v1beta/models</code>，官方的和聚合转发过来的都行）。
        地址留着不动、只换模型名，程序会自己判断。</p>
      <label class="f"><span>令牌<em>${c.has_token ? "已经填过了，留空就不改" : "粘贴你的 API Key"}</em></span>
        <input type="password" id="s_token" value="" placeholder="${c.has_token ? "已保存（结尾 " + esc(c.token_tail) + "），留空表示不改" : "sk-..."}" autocomplete="off"></label>
      <label class="f"><span>模型<em>不知道就留空，点“测试连接”自动挑</em></span>
        <input type="text" id="s_model" value="${esc(c.model || "")}" list="s_models" placeholder="例如 deepseek-chat / gpt-4o-mini / qwen-plus">
        <datalist id="s_models"></datalist></label>
      <label class="f"><span>断句力度<em>默认“克制”最像一个真人在念</em></span>
        <select id="s_style">
          <option value="克制">克制（推荐，只在该换气的地方加）</option>
          <option value="适中">适中（长句都断一下）</option>
          <option value="细致">细致（断得多一些，适合慢节奏片子）</option>
        </select></label>
      <label class="row" id="s_on_row" style="margin:2px 0 12px"><input type="checkbox" id="s_on" ${c.enabled === true ? "checked" : ""}>
        <span>启用大模型加标点<span class="hint">（关掉就用本地模型凑合，只有逗号句号）</span></span></label>
      <div class="row" style="margin:4px 0 14px">
        <button id="s_test">测试连接</button>
        <button class="primary" id="s_save">保存</button>
        ${c.has_token ? `<button class="ghost danger" id="s_clear">清除令牌</button>` : ""}
      </div>
      <div id="s_msg" class="hint"></div>
      <details class="adv"><summary>怎么知道填什么？</summary>
        <p class="hint">从你选择的服务获取兼容地址、模型名和个人令牌。保存后点击“测试连接”。未配置时，仍可使用本地规则。</p>
        <p class="hint">加了 <code>/v1</code> 也行，程序不会重复拼。如果站点路径特殊，可以一直填到接口地址本身。</p></details>
    </div></div>
    <div><div class="panel"><h2>这个接口用来做什么</h2>
      <p class="hint">配音页和声音合成页的「加标点」键。它做的不是“语法标点”，是“配音气口”。
        同一行里位置不同，停的时间也不一样——中间的只是喘口气，很短；结尾才是话说完了：</p>
      <table class="list" style="margin-top:10px">
        <tr><th>标点</th><th>句中停</th><th>行尾停</th><th>句尾语气</th></tr>
        <tr><td>、</td><td>120ms</td><td>200ms</td><td>微微上挑</td></tr>
        <tr><td>，</td><td>200ms</td><td>350ms</td><td>轻轻一挑，话没说完</td></tr>
        <tr><td>；</td><td>220ms</td><td>400ms</td><td>—</td></tr>
        <tr><td>：</td><td>180ms</td><td>320ms</td><td>—</td></tr>
        <tr><td>。</td><td>不用</td><td>700ms</td><td>往下收，这句完了</td></tr>
        <tr><td>！</td><td>不用</td><td>750ms</td><td>先压后扬</td></tr>
        <tr><td>？</td><td>不用</td><td>750ms</td><td>明显上扬</td></tr>
        <tr><td>…</td><td>不用</td><td>900ms</td><td>往下拖，余音未尽</td></tr>
      </table>
      <p class="hint" style="margin-top:10px">句中一律用逗号、顿号，不会用句号——句号会把语调当场收死，
        而且停 0.7 秒，一句话中间出现这种停顿听起来就是被剁成了两截。</p>
      <p class="hint">《》「」“”（）这些符号配音引擎会直接丢掉，不产生停顿，所以加标点时不会用它们。</p>
      <p class="hint">加标点会给每一行都标上：每一行结尾都有标点，连着说的重复词（好的好的、对对对）也会断开。</p>
      <p class="hint">你自己写的换行不会被当断句，配音会自然地连下去；只有超过 90 字才会按换行分开念。</p>
      <p class="hint">加标点时，你的文字、换行、空行和 <code>#!4000ms#</code> 停顿标记一个都不会动——
        <code>#!4000ms#</code> 会一直在标点的后面（先念完、收住，再停那 4 秒）。
        程序会逐字核对，大模型改了字这一次就直接作废，不会写坏你的稿子。</p>
    </div></div></div>`;
  $("#s_style").value = c.punc_style || "克制";
  const msg = (t, err = false) => { const d = $("#s_msg"); d.textContent = t; d.style.color = err ? "#c0392b" : ""; };
  const readForm = () => ({ url: $("#s_url").value.trim(), token: $("#s_token").value.trim(),
    model: $("#s_model").value.trim(), punc_style: $("#s_style").value,
    enabled: $("#s_on") ? $("#s_on").checked : false });
  const fillModels = (list) => {
    const dl = $("#s_models");
    dl.innerHTML = (list || []).map((x) => `<option value="${esc(x)}"></option>`).join("");
    models = list || [];
  };
  $("#s_test").onclick = async () => {
    const b = readForm();
    if (!b.url) { msg("先填服务地址", true); return; }
    if (!b.token && !c.has_token) { msg("先填令牌", true); return; }
    $("#s_test").disabled = true; msg("正在连…");
    try {
      const r = await api("/api/settings/test", { json: b });
      fillModels(r.models);
      if (!b.model && r.model) $("#s_model").value = r.model;
      const fmtName = { anthropic: "Anthropic 格式", gemini: "Gemini 格式", gemini_list: "Gemini 格式" }[r.format] || "OpenAI 兼容格式";
      msg(`通了。用的是 ${r.model}（${fmtName}），它回了一句“${r.reply}”。`
        + (r.models.length ? `这个令牌能用 ${r.models.length} 个模型。` : ""));
    } catch (e) { msg(e.message, true); }
    finally { $("#s_test").disabled = false; }
  };
  $("#s_save").onclick = async () => {
    const b = readForm();
    if (!b.url) { msg("先填服务地址", true); return; }
    try {
      const r = await api("/api/settings", { method: "PUT", json: b });
      msg(r.ready ? "保存好了。现在可以用「加标点」了。" : "保存好了，但地址或令牌还没填全，加标点会先用本地模型。", !r.ready);
      if (b.token) { c.has_token = true; c.token_tail = b.token.slice(-4); $("#s_token").value = ""; }
    } catch (e) { msg(e.message, true); }
  };
  if ($("#s_clear")) $("#s_clear").onclick = async () => {
    if (!confirm("清除已保存的令牌？清除后“加标点”会用本地模型。")) return;
    try { await api("/api/settings", { method: "PUT", json: { clear_token: true } }); toast("已清除"); pages.settings(m); }
    catch (e) { msg(e.message, true); }
  };
};

/* ---------------- 页面：帮助（遇到问题时用，不暴露内部模块） ---------------- */
pages.help = async (m) => {
  const jobs = await api("/api/jobs");
  const jName = { queued: "排队", running: "进行中", done: "完成", error: "没成功", cancelled: "已取消" };
  m.innerHTML = `<div class="page-head"><div><h1>帮助</h1><p>每个功能第一次使用时需要加载声音模型，大约等 1~3 分钟，之后就快了。遇到问题时，把下面的记录或日志文件夹发给技术支持。</p></div>
    <div class="row"><button id="h_data">打开数据文件夹</button><button id="h_logs">打开日志文件夹</button></div></div>
    <div class="cols"><div><div class="panel"><h2>最近的操作</h2>${jobs.length ? `<table class="list">${jobs.map((j) => `<tr><td>${esc(j.title)}<div class="hint">${esc(j.error || j.msg || "")}</div></td>
      <td><span class="tag ${j.status === "done" ? "teal" : j.status === "error" ? "red" : "gold"}">${jName[j.status] || j.status}</span></td>
      <td><button class="small ghost" data-job="${j.id}">详细记录</button></td></tr>`).join("")}</table>` : `<div class="empty">这次打开后还没有操作记录</div>`}
      <pre class="log" id="h_log" style="margin-top:12px" hidden></pre></div></div>
    <div><div class="panel"><h2>空间占用</h2><div id="h_st" class="hint">统计中…</div>
      <p class="hint">“清理”会删掉：临时录音和语气参考音频、操作日志、已训练完成项目的原始素材（声音、作品、校对后的片段都保留）。</p>
      <button id="h_clean">清理临时文件</button></div>
      <div class="panel"><h2>常见问题</h2>
      <h3>第一次点生成要等很久？</h3><p class="hint">正常。软件会在后台加载对应的声音模型，同一个功能连续用就很快了；换到另一种功能时会自动切换，再等一次。</p>
      <h3>声音不像？</h3><p class="hint">参考片段要只有一个人说话、没有背景音乐，并把文字填准确。最像的方式是用“训练专属声音”。</p>
      <h3>提示显存不足？</h3><p class="hint">关掉游戏、剪辑软件等占显卡的程序后再试；文案分几段生成。</p>
    </div></div></div>`;
  const lg = $("#h_log");
  $$("[data-job]", m).forEach((b) => b.onclick = async () => { const r = await api("/api/jobs/" + b.dataset.job); lg.hidden = false; lg.textContent = (r.error ? "原因：" + r.error + "\n\n" : "") + (r.logs || []).join("\n"); lg.scrollTop = lg.scrollHeight; });
  const st = async () => { try { const r = await api("/api/storage");
    $("#h_st").innerHTML = `作品 <b>${r.outputs}</b> MB · 声音库 <b>${r.voices}</b> MB · 训练素材 <b>${r.train}</b> MB · 临时文件 <b>${(r.uploads + r.logs).toFixed(1)}</b> MB`; } catch {} };
  st();
  $("#h_clean").onclick = async () => {
    if (!confirm("清理临时文件？声音库、作品和训练好的声音都不会受影响。")) return;
    try { const r = await api("/api/cleanup", { method: "POST" }); toast("清理完成，腾出 " + r.freed_mb + " MB"); st(); } catch (x) { toast(x.message, true); }
  };
  $("#h_data").onclick = () => api("/api/open", { json: { dir: "." } });
  $("#h_logs").onclick = () => api("/api/open", { json: { dir: "logs" } });
};
pages.engines = (m) => { location.hash = "help"; };

/* ---------------- 路由 / 状态条 / 心跳 ---------------- */
async function route() {
  const page = location.hash.slice(1) || "tts";
  // 一个导航项可以管好几页（比如"变声"底下有声音合成和真人变声），
  // 底下的页面当前在哪个，导航项就亮哪个。
  $$("#nav a, .rail-foot a").forEach((a) => {
    const list = (a.dataset.pages || a.dataset.page || "").split(/\s+/);
    a.classList.toggle("on", list.includes(page));
  });
  const m = $("#main");
  try { await (pages[page] || pages.tts)(m); } catch (e) { m.innerHTML = `<div class="empty">${esc(e.message)}</div>`; }
  m.scrollTop = 0;
}
$$("#nav a, .rail-foot a").forEach((a) => a.onclick = () => {
  const first = (a.dataset.pages || a.dataset.page || "tts").split(/\s+/)[0];
  if (first === "train") curTrain = null;
  location.hash = first;
});
window.addEventListener("hashchange", route);

$("#stripMeter").innerHTML = "<i></i>".repeat(8);
let stripJob = null;
async function pollStatus() {
  try {
    const st = await api("/api/status");
    const run = st.jobs.find((j) => j.status === "running");
    const q = st.jobs.filter((j) => j.status === "queued").length;
    $("#strip").classList.toggle("busy", !!run);
    stripJob = run ? run.id : null;
    $("#stripCancel").hidden = !run;
    $("#stripText").textContent = run ? `${run.title} — ${run.msg}${q ? `（后面还有 ${q} 个任务）` : ""}` : "空闲";
    $("#stripBar").style.width = run ? (run.progress || 3) + "%" : "0";
  } catch { $("#stripText").textContent = "连不上本地服务，请重新打开龟龟TTS"; }
}
$("#stripCancel").onclick = async () => { if (stripJob && confirm("取消当前任务？")) await api("/api/jobs/" + stripJob + "/cancel", { method: "POST" }); };
$("#stripQuit").onclick = async () => {
  // 有任务在跑就别退出：训练跑一半被关掉，那个项目会卡在“训练中”，
  // 只能等下次启动被标成失败。所以让用户先等它做完或点取消。
  if (stripJob) { toast("现在有任务在做，等它做完或点“取消”之后再退出", true); return; }
  if (!confirm("退出龟龟TTS？\n\n三个引擎会一起关掉。下次双击桌面上的“龟龟TTS”就能重新打开。")) return;
  $("#stripText").textContent = "正在退出…";
  try { await api("/api/quit", { method: "POST" }); } catch (e) { toast(e.message, true); return; }
  // 服务关掉之后这个页面就没用了，直接给个提示，别让人对着一个死页面发呆
  document.querySelector(".strip-text").textContent = "已经退出，可以直接关掉这个页面了";
  setTimeout(() => {
    document.body.innerHTML = `<div style="display:flex;align-items:center;justify-content:center;height:100vh;
      font-size:15px;color:#5a6472;line-height:2;text-align:center">
      <div>龟龟TTS 已经关掉了。<br>要重新打开，双击桌面上的「龟龟TTS」就行。</div></div>`;
  }, 800);
};
setInterval(pollStatus, 2000); pollStatus();
setInterval(() => fetch("/api/ping").catch(() => {}), 5000); fetch("/api/ping");
window.addEventListener("pagehide", () => { try { navigator.sendBeacon("/api/bye"); } catch {} });
document.addEventListener("visibilitychange", () => { if (!document.hidden) fetch("/api/ping").catch(() => {}); });
route();
