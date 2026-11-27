const $ = (s) => document.querySelector(s);
const root = document.documentElement;

$("#theme-toggle").addEventListener("click", () => {
  const dark = root.classList.toggle("dark");
  localStorage.setItem("theme", dark ? "dark" : "light");
});

const shell = $(".app-shell");
shell.classList.toggle("collapsed", localStorage.getItem("collapsed") === "1");
$("#collapse-toggle").addEventListener("click", () => {
  const on = shell.classList.toggle("collapsed");
  localStorage.setItem("collapsed", on ? "1" : "0");
});

const sidebar = $(".sidebar");
const scrim = $(".mobile-scrim");
const setMobile = (open) => {
  sidebar.classList.toggle("mobile-open", open);
  scrim.classList.toggle("open", open);
};
$("#mobile-open").addEventListener("click", () => setMobile(true));
scrim.addEventListener("click", () => setMobile(false));

let toastTimer;
window.notify = (message) => {
  const toast = $("#toast");
  $("#toast-text").textContent = message;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (toast.hidden = true), 2800);
};
