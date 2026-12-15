import { Radar } from 'react-chartjs-2';
import './ChartSetup.js';
import { DATASET_NAMES } from '../theme.js';

// Radar: per area, how much the text looks like that training set (router) and what that area's expert scored.
// Click a legend entry to hide or show a series.
export default function AreaRadarChart({ model }) {
  const areaProbs = model?.area_probabilities;
  const expertProbs = model?.expert_probabilities;
  if (!areaProbs || !expertProbs) return null;

  const areas = Object.keys(areaProbs);
  const percent = (value) => Math.round(Number(value) * 1000) / 10;
  const data = {
    labels: areas.map((area) => DATASET_NAMES[area] || area),
    datasets: [
      {
        label: 'Area match (router)',
        data: areas.map((area) => percent(areaProbs[area])),
        borderColor: '#5474c8',
        backgroundColor: 'rgba(84, 116, 200, 0.2)',
        fill: true,
      },
      {
        label: 'Expert misleading score',
        data: areas.map((area) => percent(expertProbs[area])),
        borderColor: '#ef8f00',
        backgroundColor: 'rgba(239, 143, 0, 0.15)',
        fill: true,
      },
    ],
  };
  const options = {
    scales: { r: { min: 0, max: 100, ticks: { stepSize: 25, backdropColor: 'transparent' } } },
    plugins: {
      legend: { position: 'bottom', labels: { boxWidth: 10, usePointStyle: true } },
      tooltip: { callbacks: { label: (item) => ` ${item.dataset.label}: ${item.raw}%` } },
    },
  };

  return (
    <figure className="chart-box" aria-label="Area match and expert scores per training dataset">
      <figcaption>Area match vs expert score (click the legend to filter)</figcaption>
      <Radar data={data} options={options} />
    </figure>
  );
}
