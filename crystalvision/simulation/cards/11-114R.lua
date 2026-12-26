-- Sahagin Chief (11-114R): When a Water Character other than Sahagin Chief
-- enters your field, place 1 Monster Counter on Sahagin Chief.
-- Put Sahagin Chief into the Break Zone: Choose 1 Forward you control. Return
-- it to its owner's hand.
-- Put Sahagin Chief into the Break Zone: Choose up to 2 Forwards. Return them
-- to their owners' hands. You can only use this ability if 3 or more Monster
-- Counters are placed on Sahagin Chief.
-- BLOCKED (not scripted): "When a Water Character other than Sahagin Chief
-- enters your field, place 1 Monster Counter ..." and the ability that needs 3
-- Monster Counters (counters are not modelled)
local SPEC = { kind = "Forward", scope = "mine" }
return {
    activated = {
        discard_source = true,
        condition = function(ctx) return ctx:has_target(SPEC) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(SPEC)
            if target then target:return_to_hand() end
        end,
    },
}
