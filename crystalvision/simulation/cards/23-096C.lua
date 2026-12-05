-- Apkallu (Monster): when it enters the field, draw 1 card.
return {
    on_enter = function(ctx)
        ctx:draw(1)
    end,
}
