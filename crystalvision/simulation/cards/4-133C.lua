-- Viking (4-133C): When Viking enters the field, draw 1 card.
-- When Viking leaves the field, draw 1 card.
return {
    on_enter = function(ctx) ctx:draw(1) end,
    on_leave_field = function(ctx) ctx:draw(1) end,
}
