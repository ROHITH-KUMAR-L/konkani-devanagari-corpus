// Entry point: mount <App /> into the <div id="root"> of index.html.
import React from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./style.css";

createRoot(document.getElementById("root")).render(<App />);
