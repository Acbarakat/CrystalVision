-- Reddas: Reddas must attack at least once per turn if possible. When Reddas
-- attacks, the Forwards other than Reddas you control gain +1000 power until
-- the end of the turn.
return {
    must_attack = true,
    on_attack = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine", exclude_self = true })) do
            forward:gain_power(1000)
        end
    end,
}
