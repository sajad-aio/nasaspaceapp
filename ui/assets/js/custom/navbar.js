(() => { // webpackBootstrap
  var __webpack_exports__ = {};


  // Notifications
  $(".navbar-notifications").on('click', function (e)  {
    $(".navbar-notifications__dropdown").toggleClass("active");
  })

  // Profile Menu 
  $(".navbar-profile-menu").on('click', function (e)  {
    $(".navbar-profile-menu__dropdown").toggleClass("active");
  })
  
})();
