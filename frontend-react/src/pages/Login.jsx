export default function Login() {
  return (
    <div className="login-container">
      <div className="login-card">
        <h1>Authentication not enabled</h1>
        <p>
          IndicDeepGuard Phase 0 is a local research baseline. It does not
          implement user accounts or server-side authentication.
        </p>
        <p className="security-note">
          No demo credentials are provided. Do not expose this service publicly.
        </p>
      </div>
    </div>
  );
}
