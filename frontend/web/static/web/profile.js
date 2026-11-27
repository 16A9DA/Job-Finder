const $ = (s) => document.querySelector(s);
const input = $("#resume-input");
const button = $("#upload-btn");
const bar = $("#upload-bar");
const message = $("#upload-message");

const say = (text, state) => {
  message.textContent = text;
  message.className = `upload-message ${state}`;
};

button.addEventListener("click", () => input.click());

input.addEventListener("change", () => {
  const file = input.files[0];
  input.value = "";
  if (!file) return;
  if (file.type !== "application/pdf") return say("Please choose a PDF resume.", "error");

  // Sample only: fake progress, no request is sent.
  let progress = 0;
  button.disabled = true;
  bar.hidden = false;
  say("", "");
  const timer = setInterval(() => {
    progress = Math.min(100, progress + 10);
    bar.firstElementChild.style.width = `${progress}%`;
    button.textContent = `Uploading ${progress}%`;
    if (progress < 100) return;
    clearInterval(timer);
    button.disabled = false;
    button.textContent = "Upload new resume";
    bar.hidden = true;
    say(`${file.name} received. Sample only, nothing was sent.`, "success");
    notify("Sample resume accepted");
  }, 120);
});

document.querySelectorAll("button.tag").forEach((tag) =>
  tag.addEventListener("click", () => tag.remove()),
);
document.querySelectorAll("[data-toast]").forEach((el) =>
  el.addEventListener("click", () => notify(el.dataset.toast)),
);
