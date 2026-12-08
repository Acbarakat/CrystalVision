-- Cloud: If you control a [Category (VII)] Forward other than Cloud, Cloud
-- gains +2000 power. / When Cloud enters the field, choose 1 Forward opponent
-- controls. Deal it 2000 damage.
return {
    power_grants = {
        {
            amount = 2000,
            scale = "self",
            control_category = "VII",
            control_type = "Forward",
            control_other = true,
        },
    },
    on_enter = function(ctx)
        local target = ctx:choose_opponent_forward()
        if target then target:deal_damage(2000) end
    end,
}
