-- Sahagin (7-110C): Put Sahagin into the Break Zone: Choose up to 2 Forwards
-- you control. Activate them. They gain +1000 power until the end of the turn.
-- Discard Sahagin: Choose 1 Forward of cost 1. Return it to its owner's hand.
-- You can only use this ability if Sahagin is in your hand.
-- BLOCKED (not scripted): "Discard Sahagin: ... You can only use this ability
-- if Sahagin is in your hand." (needs activated abilities usable from the hand)
local SPEC = { kind = "Forward", scope = "mine", count = 2, up_to = true }
return {
    activated = {
        discard_source = true,
        on_resolve = function(ctx)
            for _, target in ipairs(ctx:choose_targets(SPEC)) do
                target:activate()
                target:gain_power(1000)
            end
        end,
    },
}
