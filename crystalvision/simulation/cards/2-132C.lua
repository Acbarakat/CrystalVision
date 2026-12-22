-- Viking: When Viking leaves the field, draw 1 card.
return {
    on_leave_field = function(ctx)
        ctx:draw(1)
    end,
}
