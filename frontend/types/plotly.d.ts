// The dist-min bundle and the factory subpath ship without type declarations.
declare module "plotly.js-dist-min" {
  const Plotly: any;
  export default Plotly;
}

declare module "react-plotly.js/factory" {
  import { ComponentType } from "react";
  import { PlotParams } from "react-plotly.js";
  const createPlotlyComponent: (plotly: any) => ComponentType<PlotParams>;
  export default createPlotlyComponent;
}
