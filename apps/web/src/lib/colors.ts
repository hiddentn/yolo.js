const palette = ['#2563eb', '#db2777', '#059669', '#ea580c', '#7c3aed', '#0891b2', '#ca8a04', '#dc2626', '#4f46e5', '#16a34a', '#c026d3', '#0d9488']

/** One stable color per class, shared by the overlay and the detection list. */
export function classColor(labelIndex: number) {
  if (labelIndex < palette.length) return palette[labelIndex]!
  // Spread further classes around the hue circle by the golden angle.
  return `hsl(${Math.round((labelIndex * 137.508) % 360)} 72% 42%)`
}
