-- Steiner (4-129L): When Steiner enters the field, if you have received 3
-- points of damage or more, draw 1 card.
-- BLOCKED (not scripted): Dull 1 active Water Forward other than Steiner:
-- Steiner gains +1000 power until the end of the turn. The engine has no
-- "dull one of your other Forwards" ability cost.
return {
    on_enter = function(ctx)
        if ctx:controller_damage() >= 3 then ctx:draw(1) end
    end,
}
