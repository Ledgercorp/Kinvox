import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { Link, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { api, getToken, setToken } from './api.js'
import AuthPage from './pages/AuthPage.jsx'
import Home from './pages/Home.jsx'
import Enroll from './pages/Enroll.jsx'
import Verify from './pages/Verify.jsx'
import Join from './pages/Join.jsx'

const AuthContext = createContext(null)
export const useAuth = () => useContext(AuthContext)

export default function App() {
  const [user, setUser] = useState(null)
  const [loading, setLoading] = useState(!!getToken())

  const refresh = useCallback(async () => {
    if (!getToken()) return setUser(null)
    try {
      setUser(await api.get('/me'))
    } catch {
      setToken(null)
      setUser(null)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    refresh()
  }, [refresh])

  const signIn = (auth) => {
    setToken(auth.token)
    setUser(auth.user)
  }
  const signOut = () => {
    setToken(null)
    setUser(null)
  }

  if (loading) return <div className="shell"><p className="muted">Loading…</p></div>

  return (
    <AuthContext.Provider value={{ user, refresh, signIn, signOut }}>
      <div className="shell">
        <header className="topbar">
          <Link to="/" className="brand">
            <span className="logo">◉</span> Kinvox
          </Link>
          {user && (
            <nav>
              <Link to="/verify" className="nav-cta">Check a call</Link>
              <button className="link" onClick={signOut}>Sign out</button>
            </nav>
          )}
        </header>
        <main>
          <Routes>
            <Route path="/join/:token" element={<Join />} />
            <Route path="/login" element={<AuthPage mode="login" />} />
            <Route path="/signup" element={<AuthPage mode="signup" />} />
            <Route path="/" element={<RequireAuth><Home /></RequireAuth>} />
            <Route path="/enroll" element={<RequireAuth><Enroll /></RequireAuth>} />
            <Route path="/verify" element={<RequireAuth><Verify /></RequireAuth>} />
            <Route path="*" element={<Navigate to="/" />} />
          </Routes>
        </main>
      </div>
    </AuthContext.Provider>
  )
}

function RequireAuth({ children }) {
  const { user } = useAuth()
  const loc = useLocation()
  if (!user) return <Navigate to="/signup" state={{ from: loc.pathname }} replace />
  return children
}
