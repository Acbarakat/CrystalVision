-- Onion Knight: deal 5000 to a damaged Forward.
return { on_enter = function(ctx)
    local target = ctx:choose_forward_filtered("all", nil, "damaged")
    if target then target:deal_damage(5000) end
end }
