import { createRoot } from "react-dom/client";
import App from "./App.jsx";
// the typeface, bundled into the build so it works offline and in Docker
import "@fontsource/plus-jakarta-sans/400.css";
import "@fontsource/plus-jakarta-sans/500.css";
import "@fontsource/plus-jakarta-sans/600.css";
import "@fontsource/plus-jakarta-sans/700.css";
import "./styles.css";

createRoot(document.getElementById("root")).render(<App />);
