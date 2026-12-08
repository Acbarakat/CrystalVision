-- Firion: When Firion enters the field, choose 1 Forward. Deal it 4000 damage.
return {
    on_enter = function(ctx)
        local target = ctx:choose_forward()
        if target then target:deal_damage(4000) end
    end,
}
