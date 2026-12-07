// Conditional work-preference city toggle for application form.
document.addEventListener("DOMContentLoaded", function () {
  const preferenceRadios = document.querySelectorAll('input[name="preference"]');
  const offlineOptions = document.getElementById("offline-options");
  if (!offlineOptions) return;

  preferenceRadios.forEach((radio) => {
    radio.addEventListener("change", function () {
      offlineOptions.style.display = this.value === "offline" ? "block" : "none";
    });
  });
});
