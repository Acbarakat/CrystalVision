-- Al-Cid: When Al-Cid enters the field, choose 1 active Forward opponent
-- controls. You may play 1 Lightning Forward of cost 3 or less from your hand
-- onto the field. If you do so, deal it 6000 damage.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({
            kind = "Forward", scope = "opponent", dull = false,
        })
        if not target then return end
        if ctx:can_play_from_hand("Forward", "Lightning", 3) and ctx:may() then
            if ctx:play_from_hand("Forward", "Lightning", 3) then
                target:deal_damage(6000)
            end
        end
    end,
}
