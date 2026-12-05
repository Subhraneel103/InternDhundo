const routes = window.INTERNDHUNDO_ROUTES || {};
const NAV_HOME = routes.home || "/";
const AUTH_TARGET = routes.auth || "/login/";

function go(path) {
  window.location.href = path;
}

const brand = document.getElementById("nav-home");
if (brand) brand.addEventListener("click", () => go(NAV_HOME));

["ctaTop", "ctaHero", "ctaStudents", "ctaCompanies", "ctaBottom"].forEach((id) => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("click", () => go(AUTH_TARGET));
});

document.querySelectorAll(".job__apply").forEach((btn) => {
  btn.addEventListener("click", () => go(AUTH_TARGET));
});
