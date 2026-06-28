"use client";
// Build the React wrapper around the lightweight plotly dist bundle (the default
// react-plotly.js entry pulls in the full plotly.js source, which bloats the build).
import Plotly from "plotly.js-dist-min";
import createPlotlyComponent from "react-plotly.js/factory";

const Plot = createPlotlyComponent(Plotly);
export default Plot;
