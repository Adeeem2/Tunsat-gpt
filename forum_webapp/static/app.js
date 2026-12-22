(() => {
  "use strict";

  const form = document.getElementById("generate-form");
  const forumSelect = document.getElementById("forum");
  const titleInput = document.getElementById("title");
  const seedInput = document.getElementById("seed");
  const generateBtn = document.getElementById("generate-btn");
  const errorBox = document.getElementById("error-box");
  const results = document.getElementById("results");
  const resultMeta = document.getElementById("result-meta");
  const rawThread = document.getElementById("raw-thread");
  const copyAllBtn = document.getElementById("copy-all-btn");

  const postEls = {
    1: {
      card: document.querySelector('.post-card[data-post="1"]'),
      text: document.getElementById("post-1-text"),
      empty: document.getElementById("post-1-empty"),
      foot: document.getElementById("post-1-foot"),
      copy: document.querySelector('[data-copy-post="1"]'),
    },
    2: {
      card: document.querySelector('.post-card[data-post="2"]'),
      text: document.getElementById("post-2-text"),
      empty: document.getElementById("post-2-empty"),
      foot: document.getElementById("post-2-foot"),
      copy: document.querySelector('[data-copy-post="2"]'),
    },
  };

  let lastResult = null;
  let loading = false;

  function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
  }

  function clearError() {
    errorBox.hidden = true;
    errorBox.textContent = "";
  }

  function setLoading(state) {
    loading = state;
    generateBtn.disabled = state;
    generateBtn.classList.toggle("loading", state);
    generateBtn.querySelector(".btn-label").textContent = state
      ? "جاري التوليد..."
      : "ولّد المنشورين";
    forumSelect.disabled = state;
    titleInput.disabled = state;
    seedInput.disabled = state;
  }

  function copyViaTextarea(text) {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (_err) {
      ok = false;
    }
    document.body.removeChild(area);
    if (!ok) throw new Error("copy failed");
  }

  async function copyText(text, button, normalLabel) {
    if (!text) return;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {
        copyViaTextarea(text);
      }
      const old = button.textContent;
      button.textContent = "تم النسخ";
      window.setTimeout(() => {
        button.textContent = normalLabel || old;
      }, 1500);
    } catch (_err) {
      window.alert("تعذّر النسخ إلى الحافظة.");
    }
  }

  function postLabel(result, index) {
    const forum = result.forum ? `المنتدى: ${result.forum}` : "";
    const title = result.title ? `العنوان: ${result.title}` : "";
    const parts = [forum, title].filter(Boolean);
    return parts.length ? `[${parts.join(" | ")}]\n` : "";
  }

  function renderResult(data) {
    lastResult = data;
    clearError();
    results.hidden = false;

    const metaParts = [
      `المنتدى: ${data.forum}`,
      `العنوان: «${data.title}»`,
      `البذرة: ${data.seed}`,
    ];
    if (typeof data.elapsed_seconds === "number") {
      metaParts.push(`المدة: ${data.elapsed_seconds.toFixed(1)} ث`);
    }
    resultMeta.textContent = metaParts.join(" · ");

    for (const index of [1, 2]) {
      const els = postEls[index];
      const post = data.posts[index - 1] || null;
      if (post) {
        els.text.textContent = post.text;
        els.text.hidden = false;
        els.empty.hidden = true;
        els.copy.disabled = false;
        els.foot.textContent = post.stop_reason_label
          ? `سبب التوقف: ${post.stop_reason_label}`
          : "";
        els.foot.hidden = !els.foot.textContent;
      } else {
        els.text.textContent = "";
        els.text.hidden = true;
        els.empty.hidden = false;
        const why = data.ended_reason_label
          ? ` (${data.ended_reason_label})`
          : "";
        els.empty.textContent = index === 2
          ? `لم يولّد النموذج منشوراً ثانياً${why}. جرّب عنواناً آخر أو بذرة مختلفة.`
          : `لم يولّد النموذج منشوراً${why}. جرّب عنواناً آخر أو بذرة مختلفة.`;
        els.copy.disabled = true;
        els.foot.textContent = "";
        els.foot.hidden = true;
      }
    }

    rawThread.textContent = data.thread || data.prompt || "";
    copyAllBtn.disabled = false;
  }

  async function generate(event) {
    event.preventDefault();
    if (loading) return;
    clearError();

    const title = titleInput.value.trim();
    if (!title) {
      showError("الرجاء كتابة عنوان الموضوع.");
      titleInput.focus();
      return;
    }
    const seedRaw = seedInput.value.trim();
    if (seedRaw && !/^\d+$/.test(seedRaw)) {
      showError("البذرة (seed) يجب أن تكون رقماً صحيحاً، أو اتركها فارغة.");
      seedInput.focus();
      return;
    }

    setLoading(true);
    try {
      const response = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          forum: forumSelect.value,
          title,
          seed: seedRaw === "" ? null : Number(seedRaw),
        }),
      });
      let data = null;
      try {
        data = await response.json();
      } catch (_err) {
        data = null;
      }
      if (!response.ok) {
        throw new Error((data && data.error) || `فشل الطلب (${response.status}).`);
      }
      renderResult(data);
    } catch (err) {
      results.hidden = true;
      showError(err.message || "تعذّر الاتصال بالخادم. تأكد أن التطبيق يعمل.");
    } finally {
      setLoading(false);
    }
  }

  form.addEventListener("submit", generate);

  titleInput.addEventListener("input", clearError);
  seedInput.addEventListener("input", clearError);

  document.querySelectorAll(".chip[data-title]").forEach((chip) => {
    chip.addEventListener("click", () => {
      titleInput.value = chip.dataset.title || "";
      clearError();
      titleInput.focus();
    });
  });

  postEls[1].copy.addEventListener("click", () => {
    const post = lastResult && lastResult.posts[0];
    if (post) copyText(post.text, postEls[1].copy, "نسخ");
  });

  postEls[2].copy.addEventListener("click", () => {
    const post = lastResult && lastResult.posts[1];
    if (post) copyText(post.text, postEls[2].copy, "نسخ");
  });

  copyAllBtn.addEventListener("click", () => {
    if (!lastResult || !lastResult.posts.length) return;
    const blocks = lastResult.posts.map(
      (p) => `${postLabel(lastResult, p.index)}${p.text}`
    );
    copyText(blocks.join("\n\n"), copyAllBtn, "نسخ المنشورين");
  });
})();
