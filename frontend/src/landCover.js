import { getJSON } from './api'

// The 7 land cover classes of the AlbaniaSAT model.
// "code" is the same as in the database (table land_cover_classes, GET /classes).
// The colors are CSS variables from index.css, so every page, the map and Tailwind classes
// like text-lc-water use the same color. name is English, nameSq is Albanian, nameDe is German.
// These values are the fallback. When the page opens, loadLandCoverClasses() takes the
// current colors and names from the API, so they only have to be changed in the database.
export const landCoverClasses = [
  { code: 'broadleaf_forest', name: 'Broadleaf forest', nameSq: 'Pyll gjethegjerë', nameDe: 'Laubwald', variable: '--color-lc-broadleaf' },
  { code: 'coniferous_forest', name: 'Coniferous forest', nameSq: 'Pyll halor', nameDe: 'Nadelwald', variable: '--color-lc-coniferous' },
  { code: 'cropland', name: 'Cropland', nameSq: 'Tokë bujqësore', nameDe: 'Ackerland', variable: '--color-lc-cropland' },
  { code: 'grass_shrub', name: 'Grassland and shrubland', nameSq: 'Livadhe dhe shkurre', nameDe: 'Grünland und Buschland', variable: '--color-lc-grass-shrub' },
  { code: 'olive_grove', name: 'Olive groves', nameSq: 'Ullishte', nameDe: 'Olivenhaine', variable: '--color-lc-olive' },
  { code: 'built_up', name: 'Built-up', nameSq: 'Zonë e ndërtuar', nameDe: 'Bebaute Fläche', variable: '--color-lc-builtup' },
  { code: 'water', name: 'Water', nameSq: 'Ujëra', nameDe: 'Wasser', variable: '--color-lc-water' },
].map((c) => ({ ...c, color: `var(${c.variable})` }))

// Name of a class in the chosen language ('en', 'sq' or 'de')
export function className(landCoverClass, lang) {
  if (lang === 'sq') return landCoverClass.nameSq
  if (lang === 'de') return landCoverClass.nameDe
  return landCoverClass.name
}

// Takes colors and names from GET /classes. Called once in main.jsx.
// The colors are written into the CSS variables, so everything on the page changes at once.
// If the API cannot be reached, the values above stay.
export function loadLandCoverClasses() {
  return getJSON('/classes')
    .then((list) => {
      for (const item of list) {
        const landCoverClass = landCoverClasses.find((c) => c.code === item.code)
        if (!landCoverClass) continue
        if (item.color_hex) document.documentElement.style.setProperty(landCoverClass.variable, item.color_hex)
        if (item.name_en) landCoverClass.name = item.name_en
        if (item.name_sq) landCoverClass.nameSq = item.name_sq
        if (item.name_de) landCoverClass.nameDe = item.name_de
      }
    })
    .catch(() => {})
}