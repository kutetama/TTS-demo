const forms = Array.from(document.querySelectorAll(".tts-form"));
const tabs = Array.from(document.querySelectorAll(".mode-tab"));
const panels = Array.from(document.querySelectorAll(".mode-panel"));
const presetButtons = Array.from(document.querySelectorAll(".preset-button"));
const resetButtons = Array.from(document.querySelectorAll(".reset-button"));
const BASE_PATH = window.APP_BASE_PATH || "";
const statusBox = document.getElementById("status-box");
const player = document.getElementById("audio-player");
const playerCard = document.getElementById("player-card");
const downloadLink = document.getElementById("download-link");
const resultMeta = document.getElementById("result-meta");
const compareGrid = document.getElementById("compare-grid");
const progressCard = document.getElementById("progress-card");
const progressTitle = document.getElementById("progress-title");
const progressTime = document.getElementById("progress-time");
const progressFill = document.getElementById("progress-fill");
const progressMeta = document.getElementById("progress-meta");
const voiceCloneFileInputGroup = document.getElementById("voiceclone-file-input-group");
const voiceCloneSelectedFile = document.getElementById("voiceclone-selected-file");
const voiceCloneSampleCard = document.getElementById("voiceclone-sample-card");
const voiceCloneSamplePlayer = document.getElementById("voiceclone-sample-player");
const INITIAL_STATUS_TEXT = "텍스트와 설정을 입력한 뒤 Generate Audio를 누르면 결과가 여기에 표시됩니다.";

let progressTimer = null;
let currentAudioObjectUrl = null;
const compareAudioObjectUrls = [];

const PRESETS = {
  voice_design: {
    language: "Korean",
    text: "안녕하세요. 마음AI TTS VoiceDesign 모드를 점검하고 있습니다. 차분한 브리핑 톤으로 읽어주세요.",
    prompt: "차분하고 또렷한 여성 음성, 브리핑하듯 안정적인 속도, 전문적이고 과장 없는 톤으로 읽어주세요.",
    use_voiceclone_long_form: false,
    voice_design_reference_text: "",
    temperature: "0.7",
    top_p: "0.9",
    top_k: "40",
    repetition_penalty: "1.05",
    max_new_tokens: "3072",
  },
  custom_voice: {
    language: "Korean",
    speaker: "serena",
    text:
      "나는 자랑스러운 태극기 앞에\n자유롭고 정의로운 대한민국의 무궁한 영광을 위하여\n충성을 다할 것을 굳게 다짐합니다.",
    prompt: "명료하고 신뢰감 있는 톤으로 읽어주세요.",
    temperature: "0.7",
    top_p: "0.9",
    top_k: "40",
    repetition_penalty: "1.05",
    max_new_tokens: "3072",
  },
  base: {
    language: "Korean",
    ref_audio_preset: "voiceclone_demo",
    ref_text:
      "드높은 하늘을 향해, 신비로운 우주를 향해, 우리 아이들의 꿈을 키워주세요. 제 1회 제주항공 우주과학 축제가 5월 1일 제주항공 우주박물관에서 다채롭게 펼쳐집니다.",
    text:
      "나는 자랑스러운 태극기 앞에\n자유롭고 정의로운 대한민국의 무궁한 영광을 위하여\n충성을 다할 것을 굳게 다짐합니다.",
    temperature: "0.7",
    top_p: "0.9",
    top_k: "40",
    repetition_penalty: "1.05",
    max_new_tokens: "3072",
  },
};

function resolveApiPath(path) {
  return `${BASE_PATH}${path}`;
}

function listApiCandidates(path) {
  const candidates = [];
  const prefixed = resolveApiPath(path);
  if (prefixed) {
    candidates.push(prefixed);
  }
  if (!candidates.includes(path)) {
    candidates.push(path);
  }
  return candidates;
}

async function postFormWithFallback(path, formData) {
  const candidates = listApiCandidates(path);
  let lastResponse = null;

  for (const candidate of candidates) {
    const response = await fetch(candidate, {
      method: "POST",
      body: formData,
    });

    if (response.ok) {
      return { response, url: candidate };
    }

    lastResponse = { response, url: candidate };
    if (response.status !== 404) {
      return lastResponse;
    }
  }

  return lastResponse;
}

function resolveAudioUrl(url) {
  if (!url) {
    return url;
  }

  let normalizedUrl = url;
  if (url.startsWith("http://") || url.startsWith("https://")) {
    try {
      const parsed = new URL(url);
      if (["127.0.0.1", "localhost", "0.0.0.0"].includes(parsed.hostname)) {
        normalizedUrl = parsed.pathname;
      }
    } catch (error) {
      normalizedUrl = url;
    }
  }

  if (normalizedUrl.startsWith("/audio/") && BASE_PATH) {
    return `${BASE_PATH}${normalizedUrl}`;
  }
  return normalizedUrl;
}

function releaseCurrentAudioObjectUrl() {
  if (currentAudioObjectUrl) {
    URL.revokeObjectURL(currentAudioObjectUrl);
    currentAudioObjectUrl = null;
  }
}

function releaseCompareAudioObjectUrls() {
  while (compareAudioObjectUrls.length > 0) {
    URL.revokeObjectURL(compareAudioObjectUrls.pop());
  }
}

function base64ToBlob(base64Value, mimeType = "audio/wav") {
  const binary = atob(base64Value);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return new Blob([bytes], { type: mimeType });
}

function createAudioObjectUrl(base64Value, mimeType = "audio/wav") {
  const blob = base64ToBlob(base64Value, mimeType);
  const objectUrl = URL.createObjectURL(blob);
  compareAudioObjectUrls.push(objectUrl);
  return objectUrl;
}

function loadAudioIntoPlayer(audioBase64, mimeType = "audio/wav") {
  if (!audioBase64) {
    throw new Error("오디오 데이터가 비어 있습니다.");
  }

  const audioBlob = base64ToBlob(audioBase64, mimeType);
  releaseCurrentAudioObjectUrl();
  currentAudioObjectUrl = URL.createObjectURL(audioBlob);

  player.pause();
  player.removeAttribute("src");
  player.src = currentAudioObjectUrl;
  player.load();
}

function resetVoiceCloneSampleState() {
  const baseForm = document.querySelector('.tts-form[data-mode="base"]');
  const presetField = baseForm?.elements.namedItem("ref_audio_preset");
  if (presetField && "value" in presetField) {
    presetField.value = "";
  }
  voiceCloneFileInputGroup?.classList.remove("hidden");
  voiceCloneSelectedFile?.classList.add("hidden");
  voiceCloneSampleCard?.classList.add("hidden");
}

function resetResultState() {
  stopProgress();
  releaseCurrentAudioObjectUrl();
  releaseCompareAudioObjectUrls();
  statusBox.textContent = INITIAL_STATUS_TEXT;
  progressCard.classList.add("hidden");
  progressTitle.textContent = "음성 생성 준비 중";
  progressTime.textContent = "예상 0초";
  progressMeta.textContent = "요청을 분석하고 예상 소요 시간을 계산하고 있습니다.";
  progressFill.style.width = "0%";
  resultMeta.classList.add("hidden");
  resultMeta.innerHTML = "";
  compareGrid.classList.add("hidden");
  compareGrid.innerHTML = "";
  playerCard.classList.add("hidden");
  player.classList.add("hidden");
  player.pause();
  player.removeAttribute("src");
  player.load();
  downloadLink.classList.add("hidden");
  downloadLink.removeAttribute("href");
  downloadLink.removeAttribute("download");
}

function resetToInitialState() {
  forms.forEach((form) => form.reset());
  resetVoiceCloneSampleState();
  resetResultState();
  activateMode("voice_design");
}

function buildDownloadFilename(data, fallback = "tts-output.wav") {
  const outputPath = data?.output_path || "";
  const filename = outputPath.split("/").pop();
  return filename || fallback;
}

function formatPipelineName(pipeline) {
  if (pipeline === "voice_design_then_voice_clone") {
    return "VoiceDesign -> VoiceClone";
  }
  return pipeline || "standard";
}

function formatResultMeta(data) {
  return `
    <div class="meta-row"><span>Mode</span><strong>${data.mode}</strong></div>
    <div class="meta-row"><span>Pipeline</span><strong>${formatPipelineName(data.pipeline)}</strong></div>
    <div class="meta-row"><span>Language</span><strong>${data.language}</strong></div>
    <div class="meta-row"><span>Sample Rate</span><strong>${data.sample_rate} Hz</strong></div>
    <div class="meta-row"><span>Segments</span><strong>${data.segment_count || 1}</strong></div>
    <div class="meta-row"><span>Speakers</span><strong>${data.speaker || "-"}</strong></div>
    <div class="meta-row meta-row-path"><span>Reference</span><strong title="${data.reference_text || "-"}">${data.reference_text || "-"}</strong></div>
    <div class="meta-row meta-row-path"><span>Output</span><strong title="${data.output_path}">${data.output_path}</strong></div>
  `;
}

function renderCompareResults(items) {
  releaseCompareAudioObjectUrls();
  compareGrid.innerHTML = "";

  items.forEach((item, index) => {
    const objectUrl = createAudioObjectUrl(item.audio_base64, item.audio_mime || "audio/wav");
    const article = document.createElement("article");
    article.className = "compare-card";

    const head = document.createElement("div");
    head.className = "compare-head";

    const headGroup = document.createElement("div");
    headGroup.className = "compare-title-group";

    const title = document.createElement("strong");
    title.textContent = item.speaker || `Sample ${index + 1}`;

    const caption = document.createElement("span");
    caption.className = "compare-caption";
    caption.textContent = `${item.sample_rate || 24000} Hz`;

    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = buildDownloadFilename(item, `tts-output-${index + 1}.wav`);
    link.textContent = "다운로드";

    headGroup.append(title, caption);
    head.append(headGroup, link);

    const audio = document.createElement("audio");
    audio.controls = true;
    audio.preload = "metadata";
    audio.src = objectUrl;

    article.append(head, audio);
    compareGrid.append(article);
  });
}

function formatEstimate(seconds) {
  if (seconds < 60) {
    return `예상 ${seconds}초`;
  }
  const minutes = Math.floor(seconds / 60);
  const remain = seconds % 60;
  return `예상 ${minutes}분 ${remain}초`;
}

function estimateGenerationSeconds(form) {
  const mode = form.dataset.mode || "voice_design";
  const text = (form.elements.namedItem("text")?.value || "").trim();
  const prompt = (form.elements.namedItem("prompt")?.value || "").trim();
  const refText = (form.elements.namedItem("ref_text")?.value || "").trim();
  const longFormChecked = Boolean(form.elements.namedItem("use_voiceclone_long_form")?.checked);
  const speakersRaw = (form.elements.namedItem("speaker")?.value || "").trim();
  const speakerCount = speakersRaw ? speakersRaw.split(",").map((v) => v.trim()).filter(Boolean).length : 1;
  const textWeight = Math.ceil(text.length / 28);
  const promptWeight = Math.ceil(prompt.length / 40);
  const refWeight = Math.ceil(refText.length / 35);

  if (mode === "voice_design") {
    if (longFormChecked) {
      return Math.max(18, 16 + textWeight + promptWeight + Math.ceil(text.length / 80));
    }
    return Math.max(8, 8 + textWeight + promptWeight);
  }
  if (mode === "custom_voice") {
    return Math.max(10, 7 + textWeight + promptWeight + speakerCount * 4);
  }
  return Math.max(14, 12 + textWeight + refWeight);
}

function stopProgress() {
  if (progressTimer) {
    clearInterval(progressTimer);
    progressTimer = null;
  }
}

function startProgress(form) {
  stopProgress();
  const estimateSeconds = estimateGenerationSeconds(form);
  const mode = form.dataset.mode || "voice_design";
  const longFormChecked = Boolean(form.elements.namedItem("use_voiceclone_long_form")?.checked);
  const speakersRaw = (form.elements.namedItem("speaker")?.value || "").trim();
  const speakerCount = speakersRaw ? speakersRaw.split(",").map((v) => v.trim()).filter(Boolean).length : 1;
  const startedAt = Date.now();

  progressCard.classList.remove("hidden");
  progressTitle.textContent =
    mode === "custom_voice"
      ? "선택한 speaker 음색을 생성하고 있습니다"
      : mode === "voice_design" && longFormChecked
        ? "VoiceDesign 기준 음성을 만들고 장문을 합성하고 있습니다"
        : "음성을 생성하고 있습니다";
  progressTime.textContent = formatEstimate(estimateSeconds);
  progressMeta.textContent =
    mode === "custom_voice"
      ? "선택한 화자 음색을 준비 중입니다."
      : mode === "voice_design" && longFormChecked
        ? "짧은 기준 음성을 만든 뒤 긴 본문을 분할 합성합니다."
      : "모델 응답을 기다리는 중입니다.";
  progressFill.style.width = "6%";

  progressTimer = setInterval(() => {
    const elapsed = (Date.now() - startedAt) / 1000;
    const ratio = Math.min(elapsed / estimateSeconds, 0.94);
    const eased = 6 + ratio * 88;
    progressFill.style.width = `${eased}%`;

    if (mode === "custom_voice") {
      progressMeta.textContent = `선택한 speaker 음성을 생성 중입니다. 현재 진행률 ${Math.round(eased)}%`;
    } else if (mode === "base") {
      progressMeta.textContent = `레퍼런스 음성을 반영해 합성 중입니다. 현재 진행률 ${Math.round(eased)}%`;
    } else if (mode === "voice_design" && longFormChecked) {
      progressMeta.textContent = `기준 음성 생성과 장문 분할 합성을 진행 중입니다. 현재 진행률 ${Math.round(eased)}%`;
    } else {
      progressMeta.textContent = `스타일 조건을 반영해 음성을 합성 중입니다. 현재 진행률 ${Math.round(eased)}%`;
    }
  }, 220);
}

function activateMode(mode) {
  tabs.forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.mode === mode);
  });
  panels.forEach((panel) => {
    panel.classList.toggle("active", panel.dataset.panel === mode);
  });
}

function fillPreset(mode) {
  const panel = document.querySelector(`.mode-panel[data-panel="${mode}"]`);
  const form = panel?.querySelector(".tts-form");
  const preset = PRESETS[mode];
  if (!form || !preset) {
    return;
  }

  Object.entries(preset).forEach(([name, value]) => {
    const field = form.elements.namedItem(name);
    if (field && field.type === "checkbox") {
      field.checked = Boolean(value);
    } else if (field && "value" in field) {
      field.value = value;
    }
  });

  if (mode === "base") {
    const fileField = form.elements.namedItem("ref_audio");
    if (fileField && "value" in fileField) {
      fileField.value = "";
    }
    voiceCloneFileInputGroup?.classList.add("hidden");
    voiceCloneSelectedFile?.classList.remove("hidden");
    voiceCloneSampleCard?.classList.remove("hidden");
  }

  activateMode(mode);
}

async function submitForm(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const submitButton = form.querySelector(".submit-button");
  const activeMode = form.dataset.mode;
  submitButton.disabled = true;
  statusBox.textContent = "음성을 생성하고 있습니다. 첫 요청은 모델 로드 때문에 조금 더 걸릴 수 있습니다.";
  resultMeta.classList.add("hidden");
  playerCard.classList.add("hidden");
  player.classList.add("hidden");
  downloadLink.classList.add("hidden");
  compareGrid.classList.add("hidden");
  compareGrid.innerHTML = "";
  releaseCurrentAudioObjectUrl();
  releaseCompareAudioObjectUrls();
  startProgress(form);

  const payload = new FormData(form);
  try {
    const result = await postFormWithFallback("/api/generate", payload);
    const response = result.response;
    const raw = await response.text();
    let data = null;
    try {
      data = raw ? JSON.parse(raw) : {};
    } catch (parseError) {
      throw new Error(`요청 경로 ${result.url}에서 JSON이 아닌 응답을 받았습니다: ${raw.slice(0, 120)}`);
    }

    if (!response.ok) {
      throw new Error(data.detail || "Unknown error");
    }

    statusBox.textContent =
      activeMode === "custom_voice"
        ? "선택한 speaker 음성이 준비되었습니다. 아래 플레이어에서 바로 재생할 수 있습니다."
        : activeMode === "voice_design" && data.pipeline === "voice_design_then_voice_clone"
          ? "장문 합성이 완료되었습니다. VoiceDesign 기준 음성을 만든 뒤 전체 문장을 분할 생성했습니다."
        : "생성이 완료되었습니다. 아래 플레이어에서 바로 재생할 수 있습니다.";
    stopProgress();
    progressFill.style.width = "100%";
    progressTitle.textContent = "생성이 완료되었습니다";
    progressTime.textContent = "완료";
    progressMeta.textContent = "결과 오디오가 준비되었습니다. 아래에서 재생하거나 다운로드할 수 있습니다.";
    if (data.items && data.items.length > 1) {
      renderCompareResults(data.items);
      compareGrid.classList.remove("hidden");
      playerCard.classList.add("hidden");
      downloadLink.classList.add("hidden");
      player.classList.add("hidden");
    } else {
      loadAudioIntoPlayer(data.audio_base64, data.audio_mime || "audio/wav");
      playerCard.classList.remove("hidden");
      player.classList.remove("hidden");
      downloadLink.href = currentAudioObjectUrl;
      downloadLink.download = buildDownloadFilename(data);
      downloadLink.classList.remove("hidden");
      downloadLink.textContent = "오디오 다운로드";
    }
    resultMeta.innerHTML = formatResultMeta(data);
    resultMeta.classList.remove("hidden");
    activateMode(activeMode);
  } catch (error) {
    stopProgress();
    progressTitle.textContent = "생성 실패";
    progressTime.textContent = "중단됨";
    progressFill.style.width = "100%";
    progressMeta.textContent = "요청 처리 중 오류가 발생했습니다. 입력값을 확인한 뒤 다시 시도해주세요.";
    statusBox.textContent = `생성 실패: ${error.message}`;
  } finally {
    submitButton.disabled = false;
  }
}

tabs.forEach((tab) => {
  tab.addEventListener("click", () => activateMode(tab.dataset.mode));
});

presetButtons.forEach((button) => {
  button.addEventListener("click", () => fillPreset(button.dataset.preset));
});

resetButtons.forEach((button) => {
  button.addEventListener("click", resetToInitialState);
});

forms.forEach((form) => {
  form.addEventListener("submit", submitForm);
  const fileField = form.elements.namedItem("ref_audio");
  const presetField = form.elements.namedItem("ref_audio_preset");
  if (fileField && presetField) {
    fileField.addEventListener("change", () => {
      if (fileField.files && fileField.files.length > 0) {
        presetField.value = "";
        voiceCloneFileInputGroup?.classList.remove("hidden");
        voiceCloneSelectedFile?.classList.add("hidden");
        voiceCloneSampleCard?.classList.add("hidden");
      }
    });
  }
});

if (voiceCloneSamplePlayer) {
  voiceCloneSamplePlayer.src = `${BASE_PATH}/sample-audio/voiceclone-demo`;
}

resetToInitialState();
