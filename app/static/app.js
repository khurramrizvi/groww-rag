// Chat client. History lives in memory only: nothing is written to localStorage.
(() => {
  const thread = document.getElementById("thread");
  const welcome = document.getElementById("welcome");
  const form = document.getElementById("composer");
  const input = document.getElementById("question");
  const send = document.getElementById("send");
  const piiWarning = document.getElementById("pii-warning");
  const tpl = (id) => document.getElementById(id).content.firstElementChild.cloneNode(true);

  // Lightweight client-side check. The server enforces the full rules regardless.
  const PII = [
    [/\b[A-Z]{5}[0-9]{4}[A-Z]\b/i, "a PAN"],
    [/\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b/, "an Aadhaar number"],
    [/(?:\+91[\s-]?)?\b[6-9]\d{9}\b/, "a phone number"],
    [/[\w.+-]+@[\w-]+\.[\w.]+/, "an email address"],
    [/\botp\b\D{0,15}\d{4,8}/i, "an OTP"],
    [/\b\d{9,18}\b/, "an account number"],
  ];
  const findPii = (text) => (PII.find(([re]) => re.test(text)) || [])[1];

  let busy = false;
  let lastQuestion = "";
  let lastContext = {}; // fund + fact of the last answer; kept in memory only

  const formatDate = (iso) => {
    const d = new Date(`${iso}T00:00:00`);
    return isNaN(d) ? iso : d.toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" });
  };
  const domainOf = (url) => { try { return new URL(url).hostname.replace(/^www\./, ""); } catch { return ""; } };

  function scrollToEnd() {
    const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.scrollTo({ top: document.body.scrollHeight, behavior: reduce ? "auto" : "smooth" });
  }

  function autosize() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
    send.disabled = busy || !input.value.trim();
  }

  function addUser(text) {
    welcome?.remove();
    const el = tpl("tpl-user");
    el.querySelector(".bubble").textContent = text;
    thread.append(el);
  }

  function addResponse(data) {
    const el = tpl("tpl-answer");
    el.querySelector(".answer-text").textContent = data.answer;
    const template = el.querySelector(".source");
    if (!["answer", "about", "clarify"].includes(data.type)) el.classList.add("is-note");

    // One numbered source line per citation (several when an answer covers several funds).
    const citations = data.citations?.length ? data.citations : (data.citation ? [data.citation] : []);
    citations.forEach((cite, i) => {
      const source = i === 0 ? template : template.cloneNode(true);
      source.querySelector(".source-num").textContent = String(i + 1);
      const link = source.querySelector(".source-link");
      link.href = cite.url;
      link.textContent = cite.title;
      const parts = [domainOf(cite.url)];
      const last = i === citations.length - 1;
      if (data.last_updated && last) parts.push(`Last updated from sources: ${formatDate(data.last_updated)}`);
      else if (data.type !== "answer" && last) parts.push("Learn more from this official source");
      source.querySelector(".source-meta").textContent = parts.join(". ");
      if (i > 0) el.append(source);
    });
    if (!citations.length) template.remove();
    if (citations.length > 1) el.classList.add("multi-source");

    // Remember the fund and fact so "what about its benchmark?" can follow on.
    if (data.context) lastContext = { ...lastContext, ...data.context };
    thread.append(el);
  }

  function addError(message) {
    const el = tpl("tpl-answer");
    el.classList.add("is-note", "msg-error");
    el.querySelector(".answer-text").textContent = message;
    const source = el.querySelector(".source");
    source.replaceChildren();
    source.style.background = "transparent";
    source.style.borderLeft = "0";
    source.style.padding = "0";
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "retry";
    retry.textContent = "Try again";
    retry.addEventListener("click", () => { el.remove(); ask(lastQuestion, { echo: false }); });
    source.append(retry);
    thread.append(el);
  }

  async function ask(question, { echo = true } = {}) {
    if (busy) return;
    const pii = findPii(question);
    if (pii) {
      piiWarning.textContent = `This looks like it contains ${pii}. For your privacy, remove personal details and ask again.`;
      piiWarning.hidden = false;
      input.focus();
      return;
    }
    piiWarning.hidden = true;
    lastQuestion = question;
    busy = true;
    if (echo) addUser(question);
    input.value = "";
    autosize();
    const thinking = tpl("tpl-thinking");
    thread.append(thinking);
    scrollToEnd();

    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, context: lastContext }),
      });
      thinking.remove();
      if (res.status === 422) {
        addError("Questions can be up to 500 characters. Shorten it and send again.");
      } else if (!res.ok) {
        addError("The assistant couldn't answer just now.");
      } else {
        addResponse(await res.json());
      }
    } catch {
      thinking.remove();
      addError("Couldn't reach the assistant. Check your connection.");
    } finally {
      busy = false;
      autosize();
      scrollToEnd();
      input.focus();
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (q) ask(q);
  });
  input.addEventListener("input", () => { piiWarning.hidden = true; autosize(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      form.requestSubmit();
    }
  });
  document.querySelectorAll(".example").forEach((btn) =>
    btn.addEventListener("click", () => ask(btn.textContent.trim())));

  autosize();
  input.focus();
})();
