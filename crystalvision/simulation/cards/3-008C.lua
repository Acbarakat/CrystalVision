-- Cloud (3-008C): If you control a [Category (VII)] Forward other than
-- Cloud, Cloud gains Brave.
-- 《ダル》: Choose 1 attacking Forward. It gains +2000 power until the end of
-- the turn.
return {
    conditional_keywords = {
        {
            keyword = "Brave",
            condition = { kind = "Forward", scope = "mine", category = "VII", exclude_self = true, min = 1 },
        },
    },
    activated = {
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", attacking = true })
            if target then target:gain_power(2000) end
        end,
    },
}
