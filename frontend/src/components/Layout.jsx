import { useEffect, useState } from "react";
import { Link, NavLink, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext.jsx";
import { healthApi } from "../services/api.js";

export default function Layout({ children }) {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [apiStatus, setApiStatus] = useState("checking");

  useEffect(() => {
    let active = true;
    healthApi
      .check()
      .then((res) => {
        if (active) setApiStatus(res?.status === "healthy" ? "online" : "offline");
      })
      .catch(() => {
        if (active) setApiStatus("offline");
      });
    return () => {
      active = false;
    };
  }, []);

  function recheckHealth() {
    setApiStatus("checking");
    healthApi
      .check()
      .then((res) => setApiStatus(res?.status === "healthy" ? "online" : "offline"))
      .catch(() => setApiStatus("offline"));
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-group">
          <Link to="/" className="brand">
            <span className="brand-mark">o</span> optiwealth
          </Link>
          {apiStatus !== "checking" && (
            <button
              type="button"
              onClick={recheckHealth}
              className={`status-pill ${apiStatus === "online" ? "status-online" : "status-offline"}`}
              title="Click to re-check backend API health"
            >
              <span className="status-indicator-dot" />
              {apiStatus === "online" ? "API Live" : "API Offline"}
            </button>
          )}
        </div>

        <nav className="nav-links" aria-label="Main navigation">
          {user ? (
            <>
              <NavLink to="/dashboard" className={({ isActive }) => (isActive ? "active" : "")}>
                Overview
              </NavLink>
              <NavLink to="/goals" className={({ isActive }) => (isActive ? "active" : "")}>
                Goals
              </NavLink>
              <NavLink to="/holdings" className={({ isActive }) => (isActive ? "active" : "")}>
                Holdings
              </NavLink>
              <NavLink to="/portfolio" className={({ isActive }) => (isActive ? "active" : "")}>
                Portfolio
              </NavLink>
              <NavLink to="/risk-profile" className={({ isActive }) => (isActive ? "active" : "")}>
                Risk Profile
              </NavLink>
              <div className="user-menu">
                <span className="user-email-chip" title={`Signed in as ${user.email}`}>
                  <span className="user-avatar-circle">{user.email.charAt(0).toUpperCase()}</span>
                  <span className="user-email-text">{user.email}</span>
                </span>
                <button
                  className="nav-logout"
                  onClick={() => {
                    logout();
                    navigate("/");
                  }}
                >
                  Log out
                </button>
              </div>
            </>
          ) : (
            <>
              <Link to="/#how-it-works">How It Works</Link>
              <Link to="/#benefits">Benefits</Link>
              <Link to="/login" className="nav-login">
                Log In
              </Link>
              <Link to="/register" className="button button-small">
                Get Started <span>↗</span>
              </Link>
            </>
          )}
        </nav>
      </header>

      <main>{children}</main>

      <footer className="footer">
        <div className="footer-left">
          <span className="brand footer-brand">
            <span className="brand-mark">o</span> optiwealth
          </span>
          <span className="footer-tagline">Smart Personal Portfolio &amp; Asset Optimization</span>
        </div>
        <div className="footer-center">
          <span className="footer-note">
            Investments in securities are subject to market risks. Always align allocations with your personal financial objectives.
          </span>
        </div>
        <div className="footer-right">
          <span className="footer-copy">© 2026 OptiWealth. All rights reserved.</span>
        </div>
      </footer>
    </div>
  );
}
