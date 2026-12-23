// Loaded only in temporary preview copies of the two production pages.
(() => {
  const wizard = Boolean(byId("install-log"));
  const panel = document.createElement("details");
  panel.id = "mock-events";
  panel.open = true;
  panel.innerHTML = "<summary>MOCK　이벤트</summary><div></div>";
  const grid = panel.querySelector("div");
  document.body.append(panel);

  function button(label, action) {
    const item = document.createElement("button");
    item.type = "button";
    item.textContent = label;
    item.onclick = async () => {
      try { await action(); }
      catch (error) { (wizard ? setError : showError)(error); }
    };
    grid.append(item);
    return item;
  }

  function step(name) {
    currentStep = steps.indexOf(name);
    updateStep();
  }

  async function job(status) {
    clearInterval(pollTimer);
    pollTimer = null;
    const error = status === "failed"
      ? (wizard ? "설치 경로에 쓰기 권한이 없습니다. 경로를 확인하고 다시 시도하십시오."
                : "com2 · SSH connection timed out. 호스트 주소와 포트를 확인하십시오.") : "";
    const logs = wizard ? ["[1/3] Checking host capabilities", "[2/3] Preparing configuration"]
                        : ["[1/3] Checking runtime networks", "[2/3] Registering com1 and com2"];
    if (status === "completed") logs.push("[3/3] All steps completed.");
    if (status.startsWith("cancel")) logs.push("Cancellation requested. Rolling back changes.");
    if (wizard) {
      setError("");
      step("install");
      byId("completion").hidden = true;
      byId("cancel-install").disabled = false;
      byId("close-installer").disabled = true;
      byId("install-status").textContent = t("install.running");
    }
    // Reuse the real job renderer with one synthetic polling response.
    const original = api;
    api = async (path, ...args) => path.startsWith("/api/job")
      ? {status, action: "prepare", logs, error} : original(path, ...args);
    try { await pollJob(); }
    finally { api = original; }
    byId(wizard ? "install-status" : "job-status").scrollIntoView({block: "center"});
  }

  if (wizard) {
    const hosts = new Map();
    function markHost(jetson) {
      for (const [host, item] of hosts) {
        item.setAttribute("aria-pressed", String((host === "jetson") === jetson));
      }
    }
    for (const [host, label] of [["pc", "PC · AMD64"], ["jetson", "Jetson"]]) {
      hosts.set(host, button(label, async () => {
        await api("/api/preview-host", {
          method: "POST", body: JSON.stringify({host}),
        });
        sessionStorage.setItem("previewLanguage", language);
        location.reload();
      }));
    }
    api("/api/context").then(info => {
      markHost(info.capabilities.jetson);
      const saved = sessionStorage.getItem("previewLanguage");
      if (saved) language = saved;
      if (saved && context) applyLanguage(saved);
    }).catch(setError);
    button("폴더 선택", () => openBrowser("prefix"));
    button("입력 오류", () => setError(t("error.roles")));
    button("설정 검토", async () => { await prepareReview(); step("review"); });
    button("경로 설정", () => step("paths"));
  } else {
    button("호스트 추가", () => byId("add-host").click());
    button("역할 추가", () => document.querySelector(".add-role:not(:disabled)").click());
    button("SSH 지문", () => probeSsh(activeSlots().find(slot =>
      slot !== document.querySelector('input[name="local-host"]:checked')?.value)));
    button("저장 알림", () => showNotice("notice.saved", "preview_lab / topology.json"));
    button("연결 오류", () => showError("com2 · SSH connection timed out (port 22)"));
    button("긴 오류", () => showError("com2 · 원격 호스트에 연결하지 못했습니다.\n" +
      "SSH 호스트 키가 등록된 지문과 다릅니다. 서버와 키를 확인하고 다시 시도하십시오.\n" +
      "SHA256:0123456789abcdefghijklmnopqrstuvwxyzABCDEFG"));
  }
  for (const [label, state] of [["진행 중", "running"], ["완료", "completed"],
       ["취소 중", "cancelling"], ["취소됨", "cancelled"], ["실패", "failed"]]) {
    button(label, () => job(state));
  }
  button("초기화", () => location.reload());
})();
