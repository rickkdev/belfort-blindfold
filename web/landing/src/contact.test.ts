// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";
import { connectContactForm } from "./contact";

describe("the local contact stub", () => {
  let form: HTMLFormElement;
  let status: HTMLElement;
  let fields: HTMLFieldSetElement;
  let email: HTMLInputElement;

  beforeEach(() => {
    form = document.createElement("form");
    form.innerHTML =
      '<fieldset disabled><input type="text" required><input type="email" required><input type="text" required></fieldset>';
    status = document.createElement("p");
    const fieldset = form.querySelector("fieldset");
    const address = form.querySelector<HTMLInputElement>('input[type="email"]');
    if (!fieldset || !address) throw new Error("Missing contact form controls");
    fields = fieldset;
    email = address;
    connectContactForm(form, status);
  });

  function submit(): Event {
    const event = new Event("submit", { cancelable: true });
    form.dispatchEvent(event);
    return event;
  }

  function fillForm(address: string): void {
    for (const input of form.querySelectorAll<HTMLInputElement>('input[type="text"]')) {
      input.value = "Example";
    }
    email.value = address;
  }

  it("enables the fields and confirms a valid inquiry without sending it", () => {
    expect(fields.disabled).toBe(false);
    fillForm("dev@example.test");

    expect(submit().defaultPrevented).toBe(true);
    expect(status.textContent).toBe("Your form passed validation. No information was sent.");
    expect(email.value).toBe("");

    email.dispatchEvent(new Event("input", { bubbles: true }));
    expect(status.textContent).toBe("");
  });

  it("does not confirm an empty form", () => {
    expect(submit().defaultPrevented).toBe(true);
    expect(status.textContent).toBe("");
  });

  it("keeps invalid input without confirming it", () => {
    fillForm("not-an-address");

    expect(submit().defaultPrevented).toBe(true);
    expect(status.textContent).toBe("");
    expect(email.value).toBe("not-an-address");
  });
});
