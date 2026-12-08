-- Fairy: its EX Burst effect activates a Forward and draws a card.
return { on_play = function(ctx) local t = ctx:choose_forward(); if t then t:activate() end; ctx:draw(1) end }
