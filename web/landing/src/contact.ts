export function connectContactForm(form: HTMLFormElement, status: HTMLElement): void {
  form.addEventListener("input", () => {
    status.textContent = "";
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (!form.reportValidity()) return;

    form.reset();
    status.textContent = "Your form passed validation. No information was sent.";
  });

  const fields = form.querySelector("fieldset");
  if (fields) fields.disabled = false;
}
