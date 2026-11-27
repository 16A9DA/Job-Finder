const $ = (s) => document.querySelector(s);
const box = $("#prompt");
const send = $("#send");
const thinking = $("#thinking");

const submit = (text) => {
  text = text.trim();
  if (!text) return;
  $("#thinking-text").textContent = `Understanding “${text}”`;
  thinking.hidden = false;
  box.value = "";
  send.disabled = true;
  notify("Sample only: not connected to a backend");
};

box.addEventListener("input", () => (send.disabled = !box.value.trim()));
box.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    submit(box.value);
  }
});
send.addEventListener("click", () => submit(box.value));
document.querySelectorAll(".suggestion").forEach((chip) =>
  chip.addEventListener("click", () => submit(chip.querySelector("span").textContent)),
);
