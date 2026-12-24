import React from "react";
import ReactDOM from "react-dom/client";
import { RouterProvider, createBrowserRouter, Navigate } from "react-router-dom";
import "./index.css";
// After index.css: xyflow's styles sit in a CSS layer, which must come after Tailwind's
// or Tailwind's reset overrides them.
import "@xyflow/react/dist/style.css";
import { AppShell } from "@/components/layout/AppShell";
import Dashboard from "@/pages/Dashboard";
import PipelineBuilder from "@/pages/PipelineBuilder";
import JobDetail from "@/pages/JobDetail";

const router = createBrowserRouter([
  {
    path: "/",
    element: <AppShell />,
    children: [
      { index: true, element: <Dashboard /> },
      { path: "builder", element: <PipelineBuilder /> },
      { path: "jobs/:jobId", element: <JobDetail /> },
      { path: "*", element: <Navigate to="/" replace /> },
    ],
  },
]);

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <RouterProvider router={router} />
  </React.StrictMode>,
);
