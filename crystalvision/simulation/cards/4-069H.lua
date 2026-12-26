-- Moogle (4-069H): When Moogle enters the field, draw 1 card.
-- When Moogle is put from the field into the Break Zone, draw 1 card.
return {
    on_enter = function(ctx) ctx:draw(1) end,
    on_leave_field = function(ctx)
        if ctx:leave_zone() == "break_zone" then ctx:draw(1) end
    end,
}
