-- Titan: dull one of your Forwards; it cannot be broken this turn.
return { on_play = function(ctx)
    local target = ctx:choose_forward_filtered("mine")
    if target then target:dull(); target:prevent_break() end
end }
