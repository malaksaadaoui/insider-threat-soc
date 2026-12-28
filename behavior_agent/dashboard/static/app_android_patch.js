// app.js PATCH — Android page router
// ====================================
// In the existing app.js, make ONE change inside route():
//
// BEFORE:
//   if(page === "data") return dataPage();
//   if(page === "lab" && DEMO) return labPage();
//   return casesPage();
//
// AFTER:
//   if(page === "data") return dataPage();
//   if(page === "lab" && DEMO) return labPage();
//   if(page === "android") return _androidRoute(arg);   // ← ADD THIS LINE
//   return casesPage();
//
// Note: `arg` is already defined in route() as the third segment of the
// hash split — e.g. for "#/android/user/USR01" it equals "user/USR01".
// _androidRoute() handles all three android sub-views internally.
