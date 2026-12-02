import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import { AuthProvider } from './auth'
import { LanguageProvider } from './i18n'
import { loadLandCoverClasses } from './landCover'
import App from './App'
import './index.css'

// Colors and names of the land cover classes from the API (the page does not wait for it)
loadLandCoverClasses()

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <BrowserRouter>
      <LanguageProvider>
        <AuthProvider>
          <App />
        </AuthProvider>
      </LanguageProvider>
    </BrowserRouter>
  </StrictMode>,
)