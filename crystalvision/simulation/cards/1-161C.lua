-- White Mage: activate a Forward.
return { on_enter = function(ctx) local t = ctx:choose_forward(); if t then t:activate() end end }
