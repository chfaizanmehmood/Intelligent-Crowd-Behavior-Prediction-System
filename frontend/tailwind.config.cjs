/** @type {import('tailwindcss').Config} */
// The colours are CSS variables (src/index.css), so the dark theme only changes the variables.
const c = name => `rgb(var(--${name}) / <alpha-value>)`;
module.exports = {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: { sans: ['"Segoe UI"', "system-ui", "-apple-system", "Roboto", "Arial", "sans-serif"] },
      colors: {
        page: c("page"), surface: c("surface"), line: c("line"), ink: c("ink"), muted: c("muted"),
        navy: { DEFAULT: c("navy"), light: c("navy-light") },
        accent: { DEFAULT: c("accent"), dark: c("accent-dark"), soft: c("accent-soft") },
        safe: { DEFAULT: c("safe"), soft: c("safe-soft") },
        warn: { DEFAULT: c("warn"), soft: c("warn-soft") },
        danger: { DEFAULT: c("danger"), soft: c("danger-soft") },
      },
      boxShadow: { card: "0 1px 2px rgba(15,23,42,.04), 0 8px 24px -12px rgba(15,23,42,.12)" },
    },
  },
  plugins: [],
};
