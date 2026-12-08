return { on_receive_damage = function(ctx)
    if not ctx:may() then return end
    local target = ctx:choose_forward_filtered("opponent")
    if target then target:deal_damage(5000) end
end }
